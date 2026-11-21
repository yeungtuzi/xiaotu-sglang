#!/usr/bin/env python3
"""纯 bf16 GEMM：Triton vs TileLang micro-bench（MUSA S5000），MoE 真实形状。

形状取 MoE 展开后的总工作量：M=40960（4096 token × topk 10）、N=1280、K=2560。
这一条不含量化解包，只回答"同形状下两套 GEMM 引擎差多少"，是 MXFP4 MoE 的上界参照。

用法：MUSA_VISIBLE_DEVICES=1 python3 gemm_ab_musa.py --dev 0
"""
import argparse
import time

import torch

# Triton 的 JIT 在模块命名空间里解析 kernel 源码，`tl` 必须是模块级名字
try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover
    triton = None
    tl = None


def bench_triton(a, b, bm=128, bn=64, bk=64, warps=8, stages=3):
    """a [M,K] bf16, b [N,K] bf16 (NT layout) -> c [M,N] bf16"""
    M, K = a.shape
    N = b.shape[0]

    @triton.jit
    def kern(A, B, C, M, N, K,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_in_group = GROUP * num_pid_n
        gid = pid // num_in_group
        first_m = gid * GROUP
        gsize = tl.minimum(num_pid_m - first_m, GROUP)
        pid_m = first_m + (pid % num_in_group) // num_pid_n
        pid_n = (pid % num_in_group) % num_pid_n
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for _ in range(0, K, BK):
            at = tl.load(a_ptrs, mask=offs_m[:, None] < M, other=0.0)
            bt = tl.load(b_ptrs)
            acc = tl.dot(at, bt, acc=acc)
            a_ptrs += BK
            b_ptrs += BK
        tl.store(C + offs_m[:, None] * N + offs_n[None, :],
                 acc.to(tl.bfloat16), mask=offs_m[:, None] < M)

    c = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    def run():
        kern[grid](a, b, c, M, N, K, BM=bm, BN=bn, BK=bk, GROUP=8,
                   num_warps=warps, num_stages=stages)
    run(); torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        run()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / 10 * 1e3, c


def bench_tilelang(a, b, bm=128, bn=128, bk=64, stages=3, threads=256):
    import tilelang
    import tilelang.language as T

    M, K = a.shape
    N = b.shape[0]

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def build(M, N, K, bm, bn, bk, stages, threads):
        @T.prim_func
        def main(
            A: T.Tensor((M, K), "bfloat16"),
            B: T.Tensor((N, K), "bfloat16"),
            C: T.Tensor((M, N), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
                As = T.alloc_shared((bm, bk), "bfloat16")
                Bs = T.alloc_shared((bn, bk), "bfloat16")
                Cl = T.alloc_fragment((bm, bn), "float32")
                T.clear(Cl)
                for k in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                    T.copy(A[by * bm, k * bk], As)
                    T.copy(B[bx * bn, k * bk], Bs)
                    T.gemm(As, Bs, Cl, transpose_B=True)
                T.copy(Cl, C[by * bm, bx * bn])

        return main

    kern = build(M, N, K, bm, bn, bk, stages, threads)
    c = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
    kern(a, b, c); torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        kern(a, b, c)
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / 10 * 1e3, c


def bench_tilelang_fp8(a, b, bm=128, bn=256, bk=128, stages=3, threads=256):
    """a [M,K] fp8_e4m3, b [N,K] fp8_e4m3 (NT) -> c [M,N] bf16"""
    import tilelang
    import tilelang.language as T

    M, K = a.shape
    N = b.shape[0]

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def build(M, N, K, bm, bn, bk, stages, threads):
        @T.prim_func
        def main(
            A: T.Tensor((M, K), "float8_e4m3fn"),
            B: T.Tensor((N, K), "float8_e4m3fn"),
            C: T.Tensor((M, N), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
                As = T.alloc_shared((bm, bk), "float8_e4m3fn")
                Bs = T.alloc_shared((bn, bk), "float8_e4m3fn")
                Cl = T.alloc_fragment((bm, bn), "float32")
                T.clear(Cl)
                for k in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                    T.copy(A[by * bm, k * bk], As)
                    T.copy(B[bx * bn, k * bk], Bs)
                    T.gemm(As, Bs, Cl, transpose_B=True)
                T.copy(Cl, C[by * bm, bx * bn])

        return main

    kern = build(M, N, K, bm, bn, bk, stages, threads)
    c = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
    kern(a, b, c); torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        kern(a, b, c)
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / 10 * 1e3, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=40960)
    ap.add_argument("--N", type=int, default=1280)
    ap.add_argument("--K", type=int, default=2560)
    ap.add_argument("--dev", type=int, default=0)
    a = ap.parse_args()
    torch.musa.set_device(a.dev)
    M, N, K = a.M, a.N, a.K
    flops = 2 * M * N * K
    torch.manual_seed(0)
    x = (torch.randn(M, K, device="musa") * 0.05).to(torch.bfloat16)
    w = (torch.randn(N, K, device="musa") * 0.05).to(torch.bfloat16)
    ref = (x.float() @ w.float().T).to(torch.bfloat16)
    print(f"M={M} N={N} K={K}  FLOPs={flops/1e9:.1f} GFLOP")
    rows = []
    cases = [
        ("triton BM128/BN64/BK64", lambda: bench_triton(x, w)),
        ("triton BM128/BN128/BK64", lambda: bench_triton(x, w, bn=128)),
        ("tilelang BM128/BN128/BK64", lambda: bench_tilelang(x, w)),
        ("tilelang BM128/BN256/BK64", lambda: bench_tilelang(x, w, bn=256)),
        ("tilelang BM64/BN128/BK64", lambda: bench_tilelang(x, w, bm=64)),
    ]
    x8 = (x.float() / 4.0).to(torch.float8_e4m3fn)
    w8 = (w.float() / 4.0).to(torch.float8_e4m3fn)
    ref8 = (x8.float() @ w8.float().T).to(torch.bfloat16)
    cases += [
        ("tilelang fp8 BM128/BN256/BK128", lambda: bench_tilelang_fp8(x8, w8)),
        ("tilelang fp8 BM128/BN256/BK64", lambda: bench_tilelang_fp8(x8, w8, bk=64)),
        ("tilelang fp8 BM128/BN128/BK128", lambda: bench_tilelang_fp8(x8, w8, bn=128)),
        ("tilelang fp8 BM256/BN256/BK128", lambda: bench_tilelang_fp8(x8, w8, bm=256)),
    ]
    for tag, fn in cases:
        try:
            ms, c = fn()
            r = ref8 if "fp8" in tag else ref
            err = (c.float() - r.float()).abs().max().item()
            rows.append((tag, ms, flops / ms / 1e9, err))
            print(f"  {tag:26s} {ms:8.2f} ms  {flops/ms/1e9:7.1f} TFLOPS  err={err:.3e}")
        except Exception as e:
            print(f"  {tag:26s} FAIL {type(e).__name__}: {str(e)[:100]}")
    print("\n=== 汇总 ===")
    for tag, ms, tf, err in rows:
        print(f"{tag:26s} {ms:8.2f} ms  {tf:7.1f} TFLOPS  err={err:.2e}")


if __name__ == "__main__":
    main()
