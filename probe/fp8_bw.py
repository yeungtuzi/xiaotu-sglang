"""验证 GEMV 是带宽瓶颈还是算力瓶颈：改变 N，看耗时是否线性、算出的 GB/s 是否接近 1.5 TB/s。"""
import time, torch
d = "musa:0"
one = torch.tensor(1.0, device=d)
K = 2560
def bench(N, dt):
    if dt == "fp8":
        W = torch.randn(N, K, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        x = torch.randn(K, 1, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        f = lambda: torch._scaled_mm(W, x, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
        nbytes = N * K * 1
    else:
        W = torch.randn(N, K, device=d, dtype=torch.bfloat16)
        x = torch.randn(K, 1, device=d, dtype=torch.bfloat16)
        f = lambda: torch.mm(W, x)
        nbytes = N * K * 2
    f(); torch.musa.synchronize(); n = 30; t0 = time.perf_counter()
    for _ in range(n): f()
    torch.musa.synchronize(); us = (time.perf_counter()-t0)/n*1e6
    print(f"N={N:6d} {dt:4s}: {us:7.1f} us  有效带宽={nbytes/us/1e3:7.1f} GB/s  读权重={nbytes/1e6:6.1f} MB", flush=True)

for N in (3200, 12800, 51200):
    bench(N, "fp8"); bench(N, "bf16")
