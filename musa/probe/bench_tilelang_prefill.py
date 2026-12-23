"""prefill 相关形状下 bf16 vs fp8 的 GEMM 吞吐（TileLang，MUSA）。"""
import time

import torch
import tilelang
import tilelang.language as T


def mm(M, N, K, bm, bn, bk, dtype, torch_dtype, accum="float", threads=128, stages=2):
    @tilelang.jit
    def _k(M, N, K, bm, bn, bk, dt):
        @T.prim_func
        def main(A: T.Tensor((M, K), dt), B: T.Tensor((K, N), dt), C: T.Tensor((M, N), "float32")):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
                As = T.alloc_shared((bm, bk), dt)
                Bs = T.alloc_shared((bk, bn), dt)
                Cl = T.alloc_fragment((bm, bn), accum)
                T.clear(Cl)
                for k in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                    T.copy(A[by * bm, k * bk], As)
                    T.copy(B[k * bk, bx * bn], Bs)
                    T.gemm(As, Bs, Cl)
                T.copy(Cl, C[by * bm, bx * bn])

        return main

    kern = _k(M, N, K, bm, bn, bk, dtype)
    A = (torch.randn(M, K, device="musa") * 0.1).to(torch_dtype)
    B = (torch.randn(K, N, device="musa") * 0.1).to(torch_dtype)
    C = torch.zeros(M, N, device="musa", dtype=torch.float32)
    kern(A, B, C)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    R = 10
    for _ in range(R):
        kern(A, B, C)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / R * 1e3
    return ms, 2 * M * N * K / ms / 1e9


# prefill 相关形状：dense 投影 (N=K=2560) 与 MoE 单专家 (N=640/2560, K=2560/320)
shapes = [
    ("dense  N=K=2560  M=4096", 4096, 2560, 2560),
    ("moe up N=640 K=2560 M=8192", 8192, 640, 2560),
    ("moe dn N=2560 K=320 M=8192", 8192, 2560, 320),
]
for tag, M, N, K in shapes:
    for dt, tdt, name in [("float16", torch.float16, "bf16/fp16"), ("float8_e4m3fn", torch.float8_e4m3fn, "fp8")]:
        bm, bn, bk = (128, 128, 64) if M >= 1024 else (64, 64, 64)
        bn = min(bn, max(64, N))
        try:
            ms, tf = mm(M, N, K, bm, bn, bk, dt, tdt)
            print(f"  {tag:28s} {name:9s}: {ms:7.2f} ms  {tf:7.1f} TFLOPS", flush=True)
        except Exception as e:
            print(f"  {tag:28s} {name:9s}: FAIL {type(e).__name__}: {str(e)[:60]}", flush=True)
