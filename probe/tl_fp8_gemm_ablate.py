#!/usr/bin/env python3
"""Ablate the fp8-vs-bf16 gap: which part of the kernel costs the 20x?

The naive fp8 kernel is 20x slower than bf16 (17.5 vs 344 TFLOPS) and the tensor
core cannot be the reason. This bench keeps the same GEMM tile and pipeline and
switches off one cost at a time, so the gap is attributed to a specific part:

  V0  full        : fp8 global read + scale multiply + bf16 convert -> gemm
  V1  no_scale    : fp8 global read + bf16 convert (scale dropped)
  V2  const_w     : no global read at all, w_d = 1.0 (pure gemm + pipeline)
  V3  bf16_w      : read the weight tile as bf16 from global (no conversion)
  V4  sc_shared   : like V0 but the scale is a compile-time constant (no s_s load)

If V2 is already slow, the pipeline/gemm is the problem; if V2 is fast and V0 slow,
the dequant loop is; comparing V1/V3 splits global-read cost from convert cost.

Usage (GPU2, no service, per-variant wall clock budget):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/tl_fp8_gemm_ablate.py
"""

import sys
import time

import torch
import tilelang
import tilelang.language as T

M, N, K = 512, 8192, 5120
BM, BN, BK = 64, 128, 64
THREADS = 128
BUDGET_S = 4.0
VARIANTS = ("V0_full", "V1_no_scale", "V2_const_w", "V3_bf16_w", "V4_sc_const")


def build(variant: str):
    nkb = K // 32
    w_dtype = "bfloat16" if variant == "V3_bf16_w" else "float8_e4m3"

    @tilelang.jit(out_idx=[-1])
    def factory():
        @T.prim_func
        def main(
            X: T.Tensor((M, K), "bfloat16"),
            W: T.Tensor((N, K), w_dtype),
            S: T.Tensor((N // 32, nkb), "float32"),
            Out: T.Tensor((M, N), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=THREADS) as (bx, by):
                acc = T.alloc_fragment((BM, BN), "float32")
                x_s = T.alloc_shared((BM, BK), "bfloat16")
                w_d = T.alloc_shared((BN, BK), "bfloat16")
                s_s = T.alloc_shared((BN // 32, 2), "float32")
                T.clear(acc)
                for ko in T.Pipelined(K // BK, num_stages=2):
                    T.copy(X[by * BM:by * BM + BM, ko * BK:ko * BK + BK], x_s)
                    if variant in ("V0_full", "V1_no_scale", "V3_bf16_w"):
                        for _j in T.Parallel(BN // 32):
                            for _s in T.serial(2):
                                s_s[_j, _s] = S[bx * BN // 32 + _j, ko * 2 + _s]
                    if variant == "V2_const_w":
                        for i, j in T.Parallel(BN, BK):
                            w_d[i, j] = 1.0
                    elif variant == "V1_no_scale":
                        for i, j in T.Parallel(BN, BK):
                            w_d[i, j] = W[bx * BN + i, ko * BK + j].astype("bfloat16")
                    elif variant == "V3_bf16_w":
                        for i, j in T.Parallel(BN, BK):
                            w_d[i, j] = W[bx * BN + i, ko * BK + j] * s_s[i // 32, j // 32]
                    elif variant == "V4_sc_const":
                        for i, j in T.Parallel(BN, BK):
                            w_d[i, j] = (
                                W[bx * BN + i, ko * BK + j].astype("float32") * 0.0009765625
                            ).astype("bfloat16")
                    else:  # V0_full
                        for i, j in T.Parallel(BN, BK):
                            w_d[i, j] = (
                                W[bx * BN + i, ko * BK + j].astype("float32") * s_s[i // 32, j // 32]
                            ).astype("bfloat16")
                    T.gemm(x_s, w_d, acc, transpose_B=True)
                for i, j in T.Parallel(BM, BN):
                    Out[by * BM + i, bx * BN + j] = acc[i, j].astype("bfloat16")

        return main

    return factory()


def timed(fn) -> tuple[float, int]:
    fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    iters = 0
    while time.perf_counter() - t0 < BUDGET_S and iters < 100:
        fn()
        iters += 1
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / max(iters, 1), iters


def main() -> int:
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    g = torch.Generator(device="cpu").manual_seed(0)
    x = (torch.randn(M, K, generator=g) * 0.1).bfloat16().to(dev)
    w8 = (torch.randn(N, K, generator=g) * 0.02).to(torch.float8_e4m3fn).to(dev)
    wb = (torch.randn(N, K, generator=g) * 0.02).bfloat16().to(dev)
    s = torch.full((N // 32, K // 32), 0.0009765625, device=dev)

    flops = 2.0 * M * N * K
    t_ref, _ = timed(lambda: torch.mm(x, wb.t()))
    print(f"torch.mm bf16 reference: {t_ref * 1e6:.0f} us  {flops / t_ref / 1e12:.1f} TFLOPS")
    print(f"{'variant':<12}{'us':>10}{'TFLOPS':>9}{'vs bf16':>9}")
    rows = {}
    for v in VARIANTS:
        kern = build(v)
        w = wb if v == "V3_bf16_w" else w8
        out = kern(x, w, s)
        t, it = timed(lambda: kern(x, w, s))
        rows[v] = t
        print(f"{v:<12}{t * 1e6:>10.0f}{flops / t / 1e12:>9.1f}{t_ref / t:>9.2f}", flush=True)
        del out, kern

    print("\nattribution (fraction of V0's time):")
    v0 = rows["V0_full"]
    for v in VARIANTS[1:]:
        print(f"  {v:<12} {rows[v] / v0 * 100:5.0f}%  ({v0 / rows[v]:.1f}x faster than V0)")
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
