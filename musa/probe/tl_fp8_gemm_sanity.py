#!/usr/bin/env python3
"""Isolate TileLang fp8 T.gemm numerics on MUSA with a minimal, scale-free case.

The FP8 MMA GEMV (probe/tl_fp8_mma.py) was 18-31% off, and after fixing a real
scale-indexing bug it stayed wrong. Before trusting any fp8 tensor-core path we
need to know whether T.gemm itself computes the right product on this backend,
with no scaling, no padding tricks, no accumulation over blocks.

Cases: C[16, N] = A[16, K] @ B[K, N]
  * fp8 e4m3 operands, fp32 accumulator, compared against an exact f32 matmul,
  * bf16 operands through the same T.gemm as a control (should match to bf16 eps).

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/tl_fp8_gemm_sanity.py
"""

import torch
import tilelang
import tilelang.language as T

M, N, K = 16, 128, 64


def build(dtype: str, acc: str = "float32"):
    @tilelang.jit(out_idx=[-1])
    def _k():
        @T.prim_func
        def main(
            A: T.Tensor((M, K), dtype),
            B: T.Tensor((K, N), dtype),
            C: T.Tensor((M, N), "float32"),
        ):
            with T.Kernel(1, threads=128) as _bx:
                a_s = T.alloc_shared((M, K), dtype)
                b_s = T.alloc_shared((K, N), dtype)
                c_f = T.alloc_fragment((M, N), acc)
                T.clear(c_f)
                T.copy(A, a_s)
                T.copy(B, b_s)
                T.gemm(a_s, b_s, c_f)
                T.copy(c_f, C)

        return main

    return _k()


def rel(a, b):
    a = a.float()
    b = b.float()
    return ((a - b).abs().max() / b.abs().max()).item()


def main() -> int:
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    g = torch.Generator(device="cpu").manual_seed(0)

    print(f"tilelang {tilelang.__version__}  shape {M}x{K} @ {K}x{N}")
    ok = True

    # control: bf16 through the same T.gemm
    a16 = (torch.randn(M, K, generator=g)).to(dev).bfloat16()
    b16 = (torch.randn(K, N, generator=g)).to(dev).bfloat16()
    ref16 = a16.float() @ b16.float()
    c16 = build("bfloat16")(a16, b16)
    e16 = rel(c16, ref16)
    print(f"  bf16 T.gemm      rel_err={e16:.5f}  {'OK' if e16 < 0.05 else 'MISMATCH'}")
    ok &= e16 < 0.05

    # fp8 e4m3, exact f32 reference
    aq = torch.randn(M, K, generator=g).to(dev).to(torch.float8_e4m3fn)
    bq = torch.randn(K, N, generator=g).to(dev).to(torch.float8_e4m3fn)
    ref8 = aq.float() @ bq.float()
    c8 = build("float8_e4m3")(aq, bq)
    e8 = rel(c8, ref8)
    print(f"  fp8  T.gemm      rel_err={e8:.5f}  {'OK' if e8 < 0.05 else 'MISMATCH'}")
    ok &= e8 < 0.05

    # same but with the fp8 tensor in the (K, N) layout the GEMV kernel uses
    bq_t = bq.t().contiguous().t()  # no-op copy, keeps layout explicit
    c8b = build("float8_e4m3")(aq, bq_t)
    e8b = rel(c8b, ref8)
    print(f"  fp8  T.gemm (explicit layout) rel_err={e8b:.5f}  {'OK' if e8b < 0.05 else 'MISMATCH'}")
    ok &= e8b < 0.05

    print("ALL PASS" if ok else "1 FAILED (fp8 T.gemm mismatch)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
