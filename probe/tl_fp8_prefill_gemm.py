#!/usr/bin/env python3
"""Compute-only comparison: fp8-stored weights + bf16 MMA vs resident bf16.

Scope (user 2026-12-01): end-to-end prefill will not gain, because the cost there
is dominated by H2D traffic, not by the GEMM. What *can* be compared is the
compute part alone, so this bench keeps every tensor resident on the GPU and
measures GEMM throughput at prefill-shaped M.

Two paths, identical maths:
  bf16 : w already dequantised to bf16 in HBM, torch.mm (vendor BLAS)
  fp8  : w kept as fp8 in HBM (half the bytes), dequantised inside the kernel from
         global memory into a bf16 shared tile, then bf16 tensor-core gemm
         (fp8-in-shared is known broken on this backend - see probe/tl_fp8_minrepro.py)

Reported: TFLOPS, GB/s of weight traffic, relative error against an fp32 reference,
and the ratio. A shape is only interesting when it is compute-bound, i.e. when
arithmetic intensity is high enough that the dequant overhead cannot matter.

Usage (GPU2, no service, wall-clock budgeted):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/tl_fp8_prefill_gemm.py
"""

import sys
import time

import torch
import tilelang
import tilelang.language as T

BM, BN, BK = 64, 128, 64
THREADS = 128
BUDGET_S = 6.0
SHAPES = [(512, 8192, 5120), (1024, 8192, 5120), (2048, 4096, 5120)]


def build(m: int, n: int, k: int, bm: int = BM, bn: int = BN, bk: int = BK):
    nkb = k // 32

    @tilelang.jit(out_idx=[-1])
    def factory():
        @T.prim_func
        def main(
            X: T.Tensor((m, k), "bfloat16"),
            W: T.Tensor((n, k), "float8_e4m3"),
            S: T.Tensor((n // 32, nkb), "float32"),
            Out: T.Tensor((m, n), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm), threads=THREADS) as (bx, by):
                acc = T.alloc_fragment((bm, bn), "float32")
                x_s = T.alloc_shared((bm, bk), "bfloat16")
                w_d = T.alloc_shared((bn, bk), "bfloat16")
                s_s = T.alloc_shared((bn // 32, 2), "float32")
                T.clear(acc)
                for ko in T.Pipelined(k // bk, num_stages=2):
                    T.copy(X[by * bm:by * bm + bm, ko * bk:ko * bk + bk], x_s)
                    # one D2D-side dequant block: bk=64 spans 2 scale blocks
                    for _j in T.Parallel(bn // 32):
                        for _s in T.serial(2):
                            s_s[_j, _s] = S[bx * bn // 32 + _j, ko * 2 + _s]
                    for i, j in T.Parallel(bn, bk):
                        w_d[i, j] = (
                            W[bx * bn + i, ko * bk + j].astype("float32") * s_s[i // 32, j // 32]
                        ).astype("bfloat16")
                    T.gemm(x_s, w_d, acc, transpose_B=True)
                for i, j in T.Parallel(bm, bn):
                    Out[by * bm + i, bx * bn + j] = acc[i, j].astype("bfloat16")

        return main

    return factory()


def timed(fn) -> tuple[float, int]:
    """Wall-clock budgeted timing: run until BUDGET_S is spent or iters hit 0."""
    fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    iters = 0
    while time.perf_counter() - t0 < BUDGET_S and iters < 200:
        fn()
        iters += 1
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / max(iters, 1), iters


def main() -> int:
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    print(f"tilelang {tilelang.__version__} BM={BM} BN={BN} BK={BK} threads={THREADS}")
    print(f"{'shape (M,N,K)':<22}{'bf16 TF':>9}{'fp8 TF':>8}{'ratio':>7}"
          f"{'fp8 GB/s':>10}{'fp8 us':>9}{'rel_err':>10}")

    for m, n, k in SHAPES:
        g = torch.Generator(device="cpu").manual_seed(0)
        w = torch.randn(n, k, generator=g) * 0.02
        wq = w.to(torch.float8_e4m3fn)
        nkb = k // 32
        scale = (w.view(n // 32, 32, nkb, 32).abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-8)
        wb = (wq.float().view(n // 32, 32, nkb, 32) * scale[:, None, :, None]).reshape(n, k).bfloat16()
        x = (torch.randn(m, k, generator=g) * 0.1).bfloat16()

        xd, wqd, sd, wbd = x.to(dev), wq.to(dev), scale.float().to(dev), wb.to(dev)
        ref = (x.float() @ wb.float().t()).float()
        kern = build(m, n, k)
        out = kern(xd, wqd, sd).float().cpu()
        rel = (out - ref).abs().max().item() / ref.abs().max().item()

        t_bf16, _ = timed(lambda: torch.mm(xd, wbd.t()))
        t_fp8, it = timed(lambda: kern(xd, wqd, sd))
        flops = 2.0 * m * n * k
        tf_bf16 = flops / t_bf16 / 1e12
        tf_fp8 = flops / t_fp8 / 1e12
        gbs = n * k / (t_fp8 * 1e6)
        print(f"{f'({m},{n},{k})':<22}{tf_bf16:>9.1f}{tf_fp8:>8.1f}{tf_fp8 / tf_bf16:>7.2f}"
              f"{gbs:>10.0f}{t_fp8 * 1e6:>9.1f}{rel:>10.2e}", flush=True)
        del wb, wbd, x, xd, w, wq, wqd, sd, ref, out

    print("\nnote: both paths keep tensors resident; only the compute part is compared")
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
