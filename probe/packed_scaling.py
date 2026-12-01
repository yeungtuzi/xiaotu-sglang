import sys, time
sys.path.insert(0, "/h/probe")
import torch
import hot_expert_pool as hep

H, I = 5120, 2304
dev = torch.device("musa", 0); torch.musa.set_device(0)
def run(P, N, K, iters=20):
    packed = torch.full((P, N, K // 2), 0x22, dtype=torch.uint8, device=dev)
    scales = torch.full((P, N, K // 32), 127, dtype=torch.uint8, device=dev)
    x = torch.ones(P, K, dtype=torch.float16, device=dev)
    eidx = torch.arange(P, dtype=torch.int64, device=dev)
    f = lambda: hep.packed_gemv(packed, scales, x, eidx, N, K)
    for _ in range(5): f()
    torch.musa.synchronize(); t0 = time.perf_counter()
    for _ in range(iters): f()
    torch.musa.synchronize()
    us = (time.perf_counter() - t0) / iters * 1e6
    mb = P * N * K // 2 / 1e6
    print(f"P={P} N={N} K={K}: {us:8.1f} us  {mb:6.1f} MB  {mb/us*1e3:5.0f} GB/s", flush=True)
    return us
run(6, 2 * I, H)
run(3, 2 * I, H)
run(1, 2 * I, H)
run(6, 2 * I // 2, H)
run(6, 2 * I // 4, H)
run(6, 2 * I, H // 2)
