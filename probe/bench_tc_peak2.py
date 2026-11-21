"""tensor core 真实峰值：预转换 fp16/fp8 张量，kernel 内不转换。"""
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
            acc += tl.dot(a, b)
        else:
            acc += tl.dot(a, b)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc)


def bench(M, N, K, BM, BN, BK, dtype, tag):
    A = (torch.randn(M, K, device=dev) * 0.1).to(dtype)
    B = (torch.randn(K, N, device=dev) * 0.1).to(dtype)
    C = torch.zeros(M, N, device=dev, dtype=torch.float32)
    grid = (M // BM, N // BN)
    fp8 = dtype == torch.float8_e4m3fn
    fn = lambda: _mm[grid](A, B, C, M, N, K, BM, BN, BK, fp8)
    try:
        fn()
        torch.musa.synchronize()
    except Exception as e:
        print(f"  {tag} {BM}x{BN}x{BK}: FAIL {str(e)[:70]}", flush=True)
        return
    t0 = time.perf_counter()
    R = 10
    for _ in range(R):
        fn()
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / R * 1e3
    tf = 2 * M * N * K / ms / 1e9
    print(f"  {tag:5s} {M}x{N}x{K} tile={BM}x{BN}x{BK}: {ms:6.2f} ms => {tf:7.1f} TFLOPS", flush=True)


print("tensor core peak (pre-converted operands)", flush=True)
for bm, bn, bk in [(128, 128, 64), (128, 256, 64), (256, 128, 64)]:
    bench(4096, 4096, 4096, bm, bn, bk, torch.float16, "fp16")
    bench(4096, 4096, 4096, bm, bn, bk, torch.float8_e4m3fn, "fp8")
