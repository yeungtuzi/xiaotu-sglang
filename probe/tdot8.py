"""MUSA 上 Triton fp8 tl.dot 是否可用、能吃多少 TFLOPS（决定'寄存器内 LUT 展开 + fp8 dot'是否可行）。"""
import time, torch, triton, triton.language as tl
d = "musa:0"

@triton.jit
def gemm(a_ptr, b_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :])
        b = tl.load(b_ptr + rk[:, None] * N + rn[None, :])
        acc += tl.dot(a, b, out_dtype=tl.float32)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16))

for dt, name in ((torch.float8_e4m3fn, "fp8"), (torch.bfloat16, "bf16")):
    M = N = K = 2048
    a = torch.randn(M, K, device=d, dtype=torch.bfloat16).to(dt)
    b = torch.randn(K, N, device=d, dtype=torch.bfloat16).to(dt)
    c = torch.empty(M, N, device=d, dtype=torch.bfloat16)
    try:
        grid = (M // 128, N // 128)
        gemm[grid](a, b, c, M, N, K, 128, 128, 64, num_warps=4)
        torch.musa.synchronize()
        n = 5; t0 = time.perf_counter()
        for _ in range(n): gemm[grid](a, b, c, M, N, K, 128, 128, 64, num_warps=4)
        torch.musa.synchronize()
        s = (time.perf_counter() - t0) / n
        print(f"tl.dot {name}: {s*1e3:.2f} ms ⇒ {2*M*N*K/s/1e12:.1f} TFLOPS", flush=True)
    except Exception as e:
        print(f"tl.dot {name}: FAIL {type(e).__name__} {str(e)[:110]}", flush=True)
