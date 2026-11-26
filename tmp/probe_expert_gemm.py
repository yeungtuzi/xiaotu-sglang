import torch, time, statistics
D = torch.device('musa')
H, I = 5120, 2304


def bench(fn, reps=20):
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        torch.musa.synchronize()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


print('has _scaled_mm', hasattr(torch, '_scaled_mm'), flush=True)
for M in (64, 128, 256, 512):
    a = torch.randn(M, H, dtype=torch.bfloat16, device=D)
    w13 = torch.randn(2 * I, H, dtype=torch.bfloat16, device=D)
    a2 = torch.randn(M, I, dtype=torch.bfloat16, device=D)
    w2 = torch.randn(H, I, dtype=torch.bfloat16, device=D)

    def run_bf16():
        torch.mm(a, w13.t())
        torch.mm(a2, w2.t())

    t = bench(run_bf16)
    flops = 2 * M * H * 2 * I + 2 * M * I * H
    print(f'M={M} bf16 ms={t*1e3:.3f} TFLOPS={flops/t/1e12:.1f}', flush=True)

# fp8 path: dequant-equivalent conversion + vendor scaled_mm
for M in (128, 256):
    try:
        a = torch.randn(M, H, device=D).to(torch.float8_e4m3fn)
        w13 = torch.randn(2 * I, H, device=D).to(torch.float8_e4m3fn)
        a2 = torch.randn(M, I, device=D).to(torch.float8_e4m3fn)
        w2 = torch.randn(H, I, device=D).to(torch.float8_e4m3fn)
        s = torch.ones(1, device=D, dtype=torch.float32)

        def run_fp8():
            torch._scaled_mm(a, w13.t(), scale_a=s, scale_b=s, out_dtype=torch.bfloat16)
            torch._scaled_mm(a2, w2.t(), scale_a=s, scale_b=s, out_dtype=torch.bfloat16)

        t = bench(run_fp8)
        flops = 2 * M * H * 2 * I + 2 * M * I * H
        print(f'M={M} fp8  ms={t*1e3:.3f} TFLOPS={flops/t/1e12:.1f}', flush=True)
    except Exception as e:
        print(f'M={M} fp8 failed: {type(e).__name__}: {e}', flush=True)
