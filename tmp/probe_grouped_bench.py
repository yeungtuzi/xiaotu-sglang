import torch, time, statistics
D = torch.device('musa')


def bench(fn, reps=10):
    for _ in range(3): fn()
    torch.musa.synchronize()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); torch.musa.synchronize(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)


for G, m in ((8, 128), (16, 128), (8, 256), (32, 128)):
    H, I = 5120, 2304
    Mt = G * m
    a = torch.randn(Mt, H, dtype=torch.bfloat16, device=D)
    w13 = torch.randn(G, H, 2 * I, dtype=torch.bfloat16, device=D)
    a2 = torch.randn(Mt, I, dtype=torch.bfloat16, device=D)
    w2 = torch.randn(G, I, H, dtype=torch.bfloat16, device=D)
    # 不均匀分组，模拟真实路由
    counts = [m - (i % 7) * 3 for i in range(G)]
    offs = torch.tensor(counts, dtype=torch.int32, device=D).cumsum(0).to(torch.int32)

    def run():
        torch._grouped_mm(a, w13, offs)
        torch._grouped_mm(a2, w2, offs)
    t = bench(run)
    flops = 2 * Mt * H * 2 * I + 2 * Mt * I * H
    print(f'grouped bf16 G={G} m~{m} Ms={Mt} ms={t*1e3:8.3f} TFLOPS={flops/t/1e12:7.1f}', flush=True)
    del a, w13, a2, w2; torch.musa.empty_cache()
