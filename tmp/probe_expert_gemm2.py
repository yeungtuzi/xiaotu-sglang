import torch, time, statistics
D = torch.device('musa')
H, I = 5120, 2304


def bench(fn, reps=15):
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); torch.musa.synchronize(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)


for M in (128, 256, 512, 1024, 2048):
    a = torch.randn(M, H, dtype=torch.bfloat16, device=D)
    # 权重按 GEMM 需要的 [K, N] 连续布局预转置（dequant 时直接写这个布局）
    w13 = torch.randn(H, 2 * I, dtype=torch.bfloat16, device=D)
    a2 = torch.randn(M, I, dtype=torch.bfloat16, device=D)
    w2 = torch.randn(I, H, dtype=torch.bfloat16, device=D)

    def run():
        torch.mm(a, w13); torch.mm(a2, w2)
    t = bench(run)
    flops = 2 * M * H * 2 * I + 2 * M * I * H
    print(f'bf16 M={M:5d} ms={t*1e3:8.3f} TFLOPS={flops/t/1e12:7.1f}', flush=True)

for N, M in ((32, 128), (32, 256), (64, 128)):
    a = torch.randn(N, M, H, dtype=torch.bfloat16, device=D)
    w13 = torch.randn(N, H, 2 * I, dtype=torch.bfloat16, device=D)
    a2 = torch.randn(N, M, I, dtype=torch.bfloat16, device=D)
    w2 = torch.randn(N, I, H, dtype=torch.bfloat16, device=D)

    def run():
        torch.bmm(a, w13); torch.bmm(a2, w2)
    t = bench(run)
    flops = N * (2 * M * H * 2 * I + 2 * M * I * H)
    print(f'bf16 bmm N={N} M={M} ms={t*1e3:8.3f} TFLOPS={flops/t/1e12:7.1f}', flush=True)

for M in (128, 512, 2048):
    try:
        a = torch.randn(M, H, device=D).to(torch.float8_e4m3fn)
        w13 = torch.randn(H, 2 * I, device=D).to(torch.float8_e4m3fn)
        a2 = torch.randn(M, I, device=D).to(torch.float8_e4m3fn)
        w2 = torch.randn(I, H, device=D).to(torch.float8_e4m3fn)
        s = torch.ones(1, device=D, dtype=torch.float32)

        def run():
            torch._scaled_mm(a, w13, scale_a=s, scale_b=s, out_dtype=torch.bfloat16)
            torch._scaled_mm(a2, w2, scale_a=s, scale_b=s, out_dtype=torch.bfloat16)
        t = bench(run)
        flops = 2 * M * H * 2 * I + 2 * M * I * H
        print(f'fp8  M={M:5d} ms={t*1e3:8.3f} TFLOPS={flops/t/1e12:7.1f}', flush=True)
    except Exception as e:
        print(f'fp8  M={M} failed: {type(e).__name__}: {e}', flush=True)

print('has _scaled_grouped_mm', hasattr(torch, '_scaled_grouped_mm'), flush=True)
