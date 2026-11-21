"""TileLang(MUSA 版) GEMM 吞吐：fp16 与 fp8。"""
import time

import torch

import tilelang
import tilelang.language as T

tilelang.cache.clear_cache() if hasattr(tilelang, "cache") else None


def matmul(M, N, K, bm, bn, bk, dtype="float16", accum="float", threads=128, stages=2):
    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), "float32"),
    ):
        with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
            As = T.alloc_shared((bm, bk), dtype)
            Bs = T.alloc_shared((bk, bn), dtype)
            Cl = T.alloc_fragment((bm, bn), accum)
            T.clear(Cl)
            for k in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                T.copy(A[by * bm, k * bk], As)
                T.copy(B[k * bk, bx * bn], Bs)
                T.gemm(As, Bs, Cl)
            T.copy(Cl, C[by * bm, bx * bn])

    return main


def bench(M, N, K, bm, bn, bk, dtype, torch_dtype, tag):
    try:
        kern = matmul(M, N, K, bm, bn, bk, dtype)
        A = (torch.randn(M, K, device="musa") * 0.1).to(torch_dtype)
        B = (torch.randn(K, N, device="musa") * 0.1).to(torch_dtype)
        C = torch.zeros(M, N, device="musa", dtype=torch.float32)
        kern(A, B, C)
        torch.musa.synchronize()
    except Exception as e:
        print(f"  {tag} {bm}x{bn}x{bk}: FAIL {type(e).__name__}: {str(e)[:90]}", flush=True)
        return
    t0 = time.perf_counter()
    R = 10
    for _ in range(R):
        kern(A, B, C)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / R * 1e3
    print(f"  {tag:5s} {bm}x{bn}x{bk}: {ms:6.2f} ms => {2*M*N*K/ms/1e9:7.1f} TFLOPS", flush=True)


M = N = K = 4096
for bm, bn, bk in [(128, 128, 64), (128, 256, 64)]:
    bench(M, N, K, bm, bn, bk, "float16", torch.float16, "fp16")
    bench(M, N, K, bm, bn, bk, "float8_e4m3fn", torch.float8_e4m3fn, "fp8")
