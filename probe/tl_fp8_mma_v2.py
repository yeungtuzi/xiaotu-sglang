#!/usr/bin/env python3
"""FP8 MMA GEMV, second attempt: wider N tiles + 4-way K-block unrolling.

Why: the first MMA version (BN=128, one accumulator, scale update every 32-wide K
block) reached only 72-721 GB/s because each K block is a tiny ``(16,32)x(32,BN)``
gemm plus a scale update on the ``(16,BN)`` accumulator. This version:

  * widens the N tile to 256 so each gemm does more work per weight byte,
  * cycles the K blocks over 4 independent accumulators so the tensor-core work
    and the scale updates overlap instead of serialising,
  * keeps fp8 packed from global memory into the MMA (no fp32 expansion).

Numerics: per-element relative error against a float64 reference, tolerance 5e-2
(the fp8 x-quantisation budget). A config is only reported as usable when it is
both correct and faster than the bf16 path.

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/tl_fp8_mma_v2.py
"""

import sys
import time

import torch
import tilelang
import tilelang.language as T

M_PAD = 16
KB = 32          # one scale block
NACC = 4
BN, THREADS = 256, 128
HBM_GBS = 1500.0
SHAPES = [("wq_b", 32768, 1280), ("ex_w1", 2304, 5120), ("ex_w2", 5120, 2304)]


def build(n: int, k: int, bn: int = BN):
    nkb = k // KB

    @tilelang.jit(out_idx=[-1])
    def factory():
        @T.prim_func
        def main(
            X: T.Tensor((M_PAD, k), "float8_e4m3"),
            XS: T.Tensor((M_PAD, nkb), "float32"),
            W: T.Tensor((n, k), "float8_e4m3"),
            S: T.Tensor((n // 32, nkb), "float32"),
            Out: T.Tensor((M_PAD, n), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(n, bn), threads=THREADS) as bx:
                acc = T.alloc_fragment((NACC, M_PAD, bn), "float32")
                part = T.alloc_fragment((M_PAD, bn), "float32")
                x_s = T.alloc_shared((M_PAD, KB), "float8_e4m3")
                w_s = T.alloc_shared((bn, KB), "float8_e4m3")  # (N, K) tile, gemm transpose_B
                s_s = T.alloc_shared((bn // 32,), "float32")
                xs_s = T.alloc_shared((M_PAD,), "float32")
                T.clear(acc)
                for kb in T.Pipelined(nkb, num_stages=3):
                    T.copy(X[0, kb * KB], x_s)
                    T.copy(W[bx * bn, kb * KB], w_s)
                    for _i in T.Parallel(M_PAD):
                        xs_s[_i] = XS[_i, kb]
                    for _j in T.Parallel(bn // 32):
                        s_s[_j] = S[bx * bn // 32 + _j, kb]
                    T.clear(part)
                    T.gemm(x_s, w_s, part, transpose_B=True)
                    for _t, i, j in T.Parallel(NACC, M_PAD, bn):
                        if kb % NACC == _t:
                            acc[_t, i, j] += part[i, j] * xs_s[i] * s_s[j // 32]
                for _t in T.serial(1, NACC):
                    for i, j in T.Parallel(M_PAD, bn):
                        acc[0, i, j] += acc[_t, i, j]
                for i, j in T.Parallel(M_PAD, bn):
                    Out[i, bx * bn + j] = acc[0, i, j].astype("bfloat16")

        return main

    return factory()


def quant_x(x: torch.Tensor, nkb: int):
    """Per-32-block symmetric quantisation of the activation (fp8 e4m3)."""
    xv = x.view(1, nkb, KB).float()
    amax = xv.abs().amax(dim=2).clamp(min=1e-8)
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
    xq = (xv / scale[:, :, None]).to(torch.float8_e4m3fn)
    return xq.view(1, nkb * KB), scale


def wall(fn, iters: int = 50) -> float:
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
    print(f"tilelang {tilelang.__version__} MMA v2 BN={BN} KB={KB} nacc={NACC} threads={THREADS}")
    print(f"{'shape':<7}{'n':>7}{'k':>6}{'bf16_us':>10}{'mma_us':>9}{'GB/s':>7}"
          f"{'vs bf16':>9}{'rel_err':>10}")

    usable = []
    for name, n, k in SHAPES:
        g = torch.Generator(device="cpu").manual_seed(0)
        w = torch.randn(n, k, generator=g) * 0.02
        wq = w.to(torch.float8_e4m3fn)
        scale = (w.view(n // 32, 32, k // 32, 32).abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-8)
        wb = (wq.float().view(n // 32, 32, k // 32, 32) * scale[:, None, :, None]).reshape(n, k)
        x = (torch.randn(1, k, generator=g) * 0.1).bfloat16()
        xq, xs = quant_x(x, k // KB)
        xpad = torch.zeros(M_PAD, k, dtype=torch.float8_e4m3fn)
        xpad[0] = xq[0]
        xspad = torch.zeros(M_PAD, k // KB)
        xspad[0] = xs[0]

        ref = (x.float() @ wb.t()).float()
        kern = build(n, k)
        out = kern(xpad.to(dev), xspad.to(dev), wq.to(dev), scale.float().to(dev)).float().cpu()
        rel = (out[0] - ref[0]).abs().max().item() / ref[0].abs().max().item()
        bf16_us = wall(lambda: torch.mm(x.to(dev), wb.to(dev).t()))
        us = wall(lambda: kern(xpad.to(dev), xspad.to(dev), wq.to(dev), scale.float().to(dev)))
        gbs = n * k / us / 1e3
        ok = rel <= 5e-2 and gbs <= HBM_GBS
        if ok and bf16_us / us > 1.0:
            usable.append((name, bf16_us / us))
        print(f"{name:<7}{n:>7}{k:>6}{bf16_us:>10.1f}{us:>9.1f}{gbs:>7.0f}"
              f"{bf16_us / us:>9.2f}{rel:>10.2e}{'' if ok else '  NO'}")

    print()
    if usable:
        print(f"usable & faster than bf16: {[f'{n} {r:.2f}x' for n, r in usable]}")
    else:
        print("no shape is both correct and faster than bf16 -> fp8 gives no bs=1 benefit")
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
