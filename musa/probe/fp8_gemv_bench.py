#!/usr/bin/env python3
"""Decode-shot FP8 block-32 GEMV vs cached-BF16 F.linear on MUSA (GPU2).

Shapes are the real dense projections of DeepSeek-V4.1-Flash layer 0
(read from the safetensors index):

    wq_a [1280, 5120]   wq_b [32768, 1280]
    wo_a [ 8192, 4096]  wo_b [ 5120,  8192]
    shared_experts.w2 [5120, 2304]

All weights are FP8 E4M3 with block-[32,32] scales, matching the checkpoint.

Reports, per (shape, M in {1,2,4}):
  * cached BF16 ``F.linear`` (current production path, FAST_BLK32_CACHE_BF16=1)
  * ``_fp8_blk32_gemv_*`` from ``tools/musa_prefill_opt.py`` (current FAST_FP8_GEMV=1)
  * a small (BN, BK, num_warps) sweep of the same kernels
plus max |diff| against the BF16 path.
"""

from __future__ import annotations

import argparse
import itertools
import sys

import torch
import triton

SHAPES = {
    "wq_a": (1280, 5120),
    "wq_b": (32768, 1280),
    "wo_a": (8192, 4096),
    "wo_b": (5120, 8192),
    "sh_w2": (5120, 2304),
}


def make_weights(n: int, k: int, device, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w_f32 = torch.randn(n, k, generator=g) * 0.02
    wq = w_f32.to(torch.float8_e4m3fn)
    scales = (w_f32.view(n // 32, 32, k // 32, 32).abs().amax(dim=(1, 3)) / 448.0).clamp(
        min=1e-8
    )
    scale = scales.to(torch.float32).contiguous()
    w_fp32 = (
        wq.to(torch.float32).view(n // 32, 32, k // 32, 32) * scale[:, None, :, None]
    ).view(n, k)
    w_bf16 = w_fp32.to(torch.bfloat16).contiguous()
    return wq.to(device), scale.to(device), w_bf16.to(device)


_MUSA = hasattr(torch, "musa")


def _sync():
    (torch.musa if _MUSA else torch.cuda).synchronize()


def _event():
    return (torch.musa if _MUSA else torch.cuda).Event(enable_timing=True)


def bench(fn, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    _sync()
    s = _event()
    e = _event()
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    _sync()
    return s.elapsed_time(e) / iters * 1000.0  # us


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="2")
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()
    if _MUSA:
        torch.musa.set_device(0)
        dev = torch.device("musa", 0)
        print(f"device={torch.musa.get_device_name(0)} (MUSA)")
    else:
        torch.cuda.set_device(int(args.gpu))
        dev = torch.device("cuda", int(args.gpu))
        print(f"device={torch.cuda.get_device_name(dev)}")

    sys.path.insert(0, "/h/sglang-qsa/python")
    import sglang.srt.layers.moe.musa_prefill_opt as mpo

    print(f"{'shape':<8}{'M':>3}{'bf16_us':>10}{'fp8_us':>10}{'speedup':>9}"
          f"{'GB/s_fp8':>10}{'maxdiff':>10}")
    for name, (n, k) in SHAPES.items():
        wq, ws, wb = make_weights(n, k, dev)
        for m in (1, 2, 4):
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16) * 0.1
            ref = torch.nn.functional.linear(x, wb)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            if m == 1:
                def fp8_call(BN=16, BK=128, W=4):
                    mpo._fp8_blk32_gemv_m1_kernel[(triton.cdiv(n, BN),)](
                        x, wq, ws, out, n, k,
                        wq.stride(0), wq.stride(1), ws.stride(0), ws.stride(1),
                        BN, BK, num_warps=W,
                    )
            else:
                def fp8_call(BN=16, BK=128, W=4):
                    mpo._fp8_blk32_gemv_smallm_kernel[(triton.cdiv(n, BN),)](
                        x, wq, ws, out, m, n, k,
                        x.stride(0), wq.stride(0), wq.stride(1),
                        ws.stride(0), ws.stride(1), out.stride(0),
                        BN, BK, num_warps=W,
                    )
            t_bf = bench(lambda: torch.nn.functional.linear(x, wb))
            t_fp = bench(fp8_call)
            diff = (out.float() - ref.float()).abs().max().item()
            bytes_moved = n * k + m * k * 2
            gbs = bytes_moved / (t_fp * 1e-6) / 1e9
            print(f"{name:<8}{m:>3}{t_bf:>10.1f}{t_fp:>10.1f}{t_bf / t_fp:>8.2f}x"
                  f"{gbs:>10.1f}{diff:>10.4f}")
            if args.sweep:
                best = (t_fp, 16, 128, 4)
                for BN, BK, W in itertools.product((8, 16, 32), (64, 128, 256), (2, 4, 8)):
                    if BK > k:
                        continue
                    try:
                        t = bench(lambda: fp8_call(BN, BK, W), warmup=10, iters=60)
                    except Exception:
                        continue
                    if t < best[0]:
                        best = (t, BN, BK, W)
                print(f"    best sweep: {best[0]:.1f} us  BN={best[1]} BK={best[2]} "
                      f"warps={best[3]}  ({best[0] / t_fp:.2f}x vs default)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
