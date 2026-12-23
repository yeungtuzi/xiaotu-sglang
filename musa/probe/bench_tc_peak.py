"""tensor core 峰值：fp16 与 fp8 的大 matmul 吞吐。"""
import time

import torch
import triton
import triton.language as tl

dev = "musa"


@triton.jit
def _mm(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, FP8: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(B + offs_k[:, None] * N + offs_n[None, :])
        if FP8:
            acc += tl.dot(a.to(tl.float8e4nv), b.to(tl.float8e4nv))
        else:
            acc += tl.dot(a.to(tl.float16), b.to(tl.float16))
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc)


def bench(M, N, K, BM, BN, BK, fp8):
    A = torch.randn(M, K, device=dev, dtype=torch.float32) * 0.1
    B = torch.randn(K, N, device=dev, dtype=torch.float32) * 0.1
    C = torch.zeros(M, N, device=dev, dtype=torch.float32)
    grid = (M // BM, N // BN)
    fn = lambda: _mm[grid](A, B, C, M, N, K, BM, BN, BK, fp8)
    try:
        fn()
        torch.musa.synchronize()
    except Exception as e:
        print(f"  {'fp8' if fp8 else 'fp16'} {BM}x{BN}x{BK}: FAIL {str(e)[:60]}", flush=True)
        return
    t0 = time.perf_counter()
    R = 10
    for _ in range(R):
        fn()
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / R * 1e3
    tf = 2 * M * N * K / ms / 1e9
    print(f"  {'fp8 ' if fp8 else 'fp16'} M{N}K={M}x{N}x{K} tile={BM}x{BN}x{BK}: {ms:6.2f} ms => {tf:7.1f} TFLOPS", flush=True)


print("tensor core peak", flush=True)
bench(4096, 4096, 4096, 128, 128, 64, False)
bench(4096, 4096, 4096, 128, 128, 64, True)
bench(4096, 4096, 4096, 64, 64, 128, True)
