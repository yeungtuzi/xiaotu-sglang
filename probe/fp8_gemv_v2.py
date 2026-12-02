#!/usr/bin/env python3
"""FP8 block-32 decode GEMV v2: hoist the per-32 scale out of the element loop.

The production kernel in ``tools/musa_prefill_opt.py`` loads one float32 scale
*per (n, k) element*, i.e. 4 B of scale traffic for every 1 B of weight
(measured 118-420 GB/s). This variant loads one scale per (n, 32-token block)
and broadcasts it, so weight traffic dominates again.

Measures against the cached-BF16 ``F.linear`` production path on GPU2.
"""

from __future__ import annotations

import argparse
import sys

import torch
import triton
import triton.language as tl

SHAPES = {
    "wq_a": (1280, 5120),
    "wq_b": (32768, 1280),
    "wo_a": (8192, 4096),
    "wo_b": (5120, 8192),
    "sh_w2": (5120, 2304),
}

_MUSA = hasattr(torch, "musa")


def _sync():
    (torch.musa if _MUSA else torch.cuda).synchronize()


def _event():
    return (torch.musa if _MUSA else torch.cuda).Event(enable_timing=True)


def bench(fn, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    _sync()
    s, e = _event(), _event()
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    _sync()
    return s.elapsed_time(e) / iters * 1000.0


@triton.jit
def _gemv_v2_kernel(
    x_ptr, w_ptr, ws_ptr, out_ptr,
    M, N: tl.constexpr, K: tl.constexpr,
    sxn, swn, sws,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BN + tl.arange(0, BN)
    mask_n = offs_n < N
    NS: tl.constexpr = BK // 32
    acc0 = tl.zeros((BN,), dtype=tl.float32)
    acc1 = tl.zeros((BN,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        w = tl.load(
            w_ptr + offs_n[:, None] * swn + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :], other=0.0,
        ).to(tl.float32)
        s = tl.load(
            ws_ptr + (offs_n // 32)[:, None] * sws + (k0 // 32 + tl.arange(0, NS))[None, :],
            mask=mask_n[:, None], other=1.0,
        ).to(tl.float32)
        w = w.reshape(BN, NS, 32) * s[:, :, None]
        w = w.reshape(BN, BK)
        x0 = tl.load(x_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        acc0 += tl.sum(w * x0[None, :], axis=1)
        if M > 1:
            x1 = tl.load(x_ptr + sxn + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            acc1 += tl.sum(w * x1[None, :], axis=1)
    tl.store(out_ptr + offs_n, acc0.to(tl.bfloat16), mask=mask_n)
    if M > 1:
        tl.store(out_ptr + sxn + offs_n, acc1.to(tl.bfloat16), mask=mask_n)


def make_weights(n: int, k: int, dev, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w_f32 = torch.randn(n, k, generator=g) * 0.02
    wq = w_f32.to(torch.float8_e4m3fn)
    scale = (w_f32.view(n // 32, 32, k // 32, 32).abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-8)
    w_bf16 = (
        wq.to(torch.float32).view(n // 32, 32, k // 32, 32) * scale[:, None, :, None]
    ).view(n, k).to(torch.bfloat16).contiguous()
    return wq.to(dev), scale.to(torch.float32).to(dev), w_bf16.to(dev)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()
    if _MUSA:
        torch.musa.set_device(0)
        dev = torch.device("musa", 0)
        print("device=", torch.musa.get_device_name(0))
    else:
        dev = torch.device("cuda", 0)

    print(f"{'shape':<8}{'M':>3}{'bf16_us':>10}{'v2_us':>10}{'speedup':>9}{'GB/s':>9}{'maxdiff':>10}")
    for name, (n, k) in SHAPES.items():
        wq, ws, wb = make_weights(n, k, dev)
        for m in (1, 2):
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16) * 0.1
            ref = torch.nn.functional.linear(x, wb)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)

            def call(BN=64, BK=128, W=4):
                _gemv_v2_kernel[(triton.cdiv(n, BN),)](
                    x, wq, ws, out, m, n, k,
                    x.stride(0), wq.stride(0), ws.stride(0),
                    BN, BK, num_warps=W,
                )

            t_bf = bench(lambda: torch.nn.functional.linear(x, wb))
            t_new = bench(call)
            diff = (out.float() - ref.float()).abs().max().item()
            gbs = (n * k) / (t_new * 1e-6) / 1e9
            print(f"{name:<8}{m:>3}{t_bf:>10.1f}{t_new:>10.1f}{t_bf / t_new:>8.2f}x{gbs:>9.0f}{diff:>10.4f}")
            if args.sweep:
                best = (t_new, 64, 128, 4)
                for BN in (32, 64, 128, 256):
                    for BK in (32, 64, 128, 256):
                        for W in (2, 4, 8):
                            if BK > k:
                                continue
                            try:
                                t = bench(lambda: call(BN, BK, W), warmup=10, iters=50)
                            except Exception:
                                continue
                            if t < best[0]:
                                best = (t, BN, BK, W)
                print(f"    best: {best[0]:.1f} us BN={best[1]} BK={best[2]} w={best[3]} ({best[0]/t_new:.2f}x)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
