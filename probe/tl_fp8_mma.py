#!/usr/bin/env python3
"""FP8 x FP8 tensor-core (MMA) decode GEMV in TileLang.

The SIMT variants expand every weight to fp32 before the MAC, so they cap out at
66-76% of HBM even though the bytes were halved. This kernel keeps both operands
packed in fp8 and lets the tensor core do the work:

    out[1, N] = sum_kb  ( x_fp8[16, 32] @ w_fp8[32, N] ) * s_w[nb, kb]

* K is walked in 32-wide blocks - exactly one MXFP8 scale block - so the weight
  scale is applied to the *accumulator* (BN values) instead of to each weight.
* x (bf16 activations) is quantised to fp8 once per 32-block with an e8m0 scale;
  that scale multiplies the same accumulator, so fp8 stays packed end to end.
* M is padded to the MMA's minimum (16 rows, row 0 carries the token). The extra
  compute is free: 16 x 270 MB of MACs is ~8 us at 1000 TFLOPS.

Weights are pre-transposed to (K, N) so the kernel can load w[32, BN] tiles
directly; the transpose is an offline layout change.

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/tl_fp8_mma.py
"""

import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import tilelang
import tilelang.language as T

HBM_GBS = 1500.0
BN, KB, THREADS, STAGES = 128, 32, 128, 3
M_PAD = 16
SHAPES = [("wq_b", 32768, 1280), ("ex_w1", 2304, 5120), ("ex_w2", 5120, 2304)]


def quant_x(x_bf16: torch.Tensor, kb: int = 32):
    """Per-32-block fp8 quantisation of x with an e8m0 (power-of-2) scale."""
    m, k = x_bf16.shape
    xb = x_bf16.float().view(m, k // kb, kb)
    amax = xb.abs().amax(dim=2).clamp(min=1e-8) / 448.0
    e8 = torch.log2(amax).ceil().clamp(min=-127, max=127)
    scale = torch.pow(2.0, e8)
    q = (xb / scale[:, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(m, k).contiguous(), scale  # scale: (m, k//32)


def make_weights(n: int, k: int, dev):
    g = torch.Generator(device="cpu").manual_seed(0)
    w = torch.randn(n, k, generator=g) * 0.02
    wq = w.to(torch.float8_e4m3fn)
    s = (w.view(n // 32, 32, k // 32, 32).abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-8)
    w_bf16 = (wq.float().view(n // 32, 32, k // 32, 32) * s[:, None, :, None]).view(n, k)
    w_bf16 = w_bf16.to(torch.bfloat16).contiguous()
    # (K, N) layout + fp8 values for the MMA path
    w_t = wq.t().contiguous()
    return w_t.to(dev), s.to(torch.float32).to(dev), w_bf16.to(dev)


def build(n: int, k: int):
    nkb = k // KB

    @tilelang.jit(out_idx=[-1])
    def jit():
        @T.prim_func
        def main(
            X: T.Tensor((M_PAD, k), "float8_e4m3"),
            XS: T.Tensor((M_PAD, nkb), "float32"),
            WT: T.Tensor((k, n), "float8_e4m3"),
            S: T.Tensor((n // 32, nkb), "float32"),
            Out: T.Tensor((1, n), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(n, BN), threads=THREADS) as bx:
                acc = T.alloc_fragment((M_PAD, BN), "float32")
                part = T.alloc_fragment((M_PAD, BN), "float32")
                x_s = T.alloc_shared((M_PAD, KB), "float8_e4m3")
                w_s = T.alloc_shared((KB, BN), "float8_e4m3")
                xs_s = T.alloc_shared((M_PAD,), "float32")
                s_s = T.alloc_shared((BN // 32,), "float32")
                T.clear(acc)
                for kb in T.Pipelined(nkb, num_stages=STAGES):
                    T.copy(X[0, kb * KB], x_s)
                    T.copy(WT[kb * KB, bx * BN], w_s)
                    for _i in T.Parallel(M_PAD):
                        xs_s[_i] = XS[_i, kb]
                    for _j in T.Parallel(BN // 32):
                        s_s[_j] = S[bx * BN // 32 + _j, kb]
                    T.clear(part)
                    T.gemm(x_s, w_s, part)
                    for i, j in T.Parallel(M_PAD, BN):
                        acc[i, j] += part[i, j] * s_s[j // 32] * xs_s[i]
                for j in T.Parallel(BN):
                    Out[0, bx * BN + j] = acc[0, j].astype("bfloat16")

        return main

    return jit()


def time_wall(fn, iters: int = 50) -> float:
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main() -> int:
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    print(f"tilelang {tilelang.__version__} MMA BN={BN} KB={KB} threads={THREADS} stages={STAGES}")
    print(f"{'shape':<7}{'n':>7}{'k':>6}{'bf16_us':>10}{'mma_us':>9}{'GB/s':>7}"
          f"{'vs bf16':>9}{'rel_err':>9}")
    ok = True
    for name, n, k in SHAPES:
        wt, s, wb = make_weights(n, k, dev)
        x1 = torch.randn(1, k, device=dev, dtype=torch.bfloat16) * 0.1
        xq, xs = quant_x(x1)
        xq16 = torch.zeros(M_PAD, k, dtype=torch.float8_e4m3fn, device=dev)
        xq16[0] = xq[0]
        xs16 = torch.zeros(M_PAD, k // KB, dtype=torch.float32, device=dev)
        xs16[0] = xs[0]

        ref = torch.mm(x1, wb.t())
        kern = build(n, k)
        out = kern(xq16, xs16, wt, s)
        rel = (out.float() - ref.float()).abs().max().item() / max(1e-6, ref.float().abs().max().item())

        bf16_us = time_wall(lambda: torch.mm(x1, wb.t()))
        mma_us = time_wall(lambda: kern(xq16, xs16, wt, s))
        gbs = n * k / mma_us / 1e3
        ok &= gbs <= HBM_GBS * 1.05
        print(f"{name:<7}{n:>7}{k:>6}{bf16_us:>10.1f}{mma_us:>9.1f}{gbs:>7.0f}"
              f"{bf16_us / mma_us:>9.2f}{rel:>9.4f}")

    print(f"\n[self-check] every GB/s <= {HBM_GBS:.0f} GB/s ceiling: {ok}")
    print("ALL PASS" if ok else "1 FAILED (implausible bandwidth)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
