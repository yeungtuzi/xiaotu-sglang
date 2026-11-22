#!/usr/bin/env python3
"""对比：HC mix 在 M=4（厂商 GEMV）vs 补齐到 M=16/32（走 tensor-core GEMM）的耗时。"""
import torch

torch.musa.set_device(0)
K, L, N = 10240, 320, 10240
g = torch.Generator(device="cpu")
g.manual_seed(5)
wd = (torch.randn(L, K, generator=g) * 0.02).to(torch.bfloat16).to("musa")
wuT = (torch.randn(L, N, generator=g) * 0.05).to(torch.bfloat16).to("musa")
xs = {m: torch.randn(m, K, generator=g).to(torch.bfloat16).to("musa") for m in (4, 8, 16, 32, 64)}


def bench(fn, n=50):
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / n * 1000


for m, x in xs.items():
    t = bench(lambda x=x: (x @ wd.T) @ wuT)
    gb = (L * K + L * N) * 2 / (t * 1e-6) / 1e9
    print(f"M={m:3d}: {t:8.1f} µs/mix   权重带宽 {gb:7.1f} GB/s")

# 拆开单独看 down / up
x4 = xs[4]
print(f"down only M=4 : {bench(lambda: x4 @ wd.T):8.1f} µs")
print(f"up   only M=4 : {bench(lambda: xs[4] @ wd.T):8.1f} µs  (含 down)")
