"""查 MUSA 设备 capability 并对 fp8e5(e5m2) 做 dot 测速。"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _mm(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, DT: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(B + offs_k[:, None] * N + offs_n[None, :])
        if DT == 0:
            acc += tl.dot(a, b)
        elif DT == 1:
            acc += tl.dot(a.to(tl.float8e5), b.to(tl.float8e5))
        elif DT == 2:
            acc += tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16))
        else:
            acc += tl.dot(a, b)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc)


try:
    tgt = triton.runtime.driver.active.get_current_target()
    print("target:", tgt, flush=True)
except Exception as e:
    print("target query failed:", e, flush=True)
try:
    from triton.backends.mtgpu.compiler import MUSAOptions

    print("MUSAOptions defaults:", [a for a in dir(MUSAOptions) if "fp8" in a or "cap" in a], flush=True)
except Exception as e:
    print("opts query failed:", e, flush=True)

M = N = K = 4096
dtypes = {0: torch.float16, 1: torch.float8_e5m2, 2: torch.bfloat16}
for dt, name in [(0, "fp16"), (1, "fp8e5"), (2, "bf16")]:
    A = (torch.randn(M, K, device="musa") * 0.1).to(dtypes[dt])
    B = (torch.randn(K, N, device="musa") * 0.1).to(dtypes[dt])
    C = torch.zeros(M, N, device="musa", dtype=torch.float32)
    grid = (M // 128, N // 128)
    fn = lambda: _mm[grid](A, B, C, M, N, K, 128, 128, 64, dt)
    try:
        fn()
        torch.musa.synchronize()
    except Exception as e:
        print(f"  {name}: FAIL {str(e)[:70]}", flush=True)
        continue
    t0 = time.perf_counter()
    R = 10
    for _ in range(R):
        fn()
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / R * 1e3
    print(f"  {name}: {ms:6.2f} ms => {2*M*N*K/ms/1e9:7.1f} TFLOPS", flush=True)
