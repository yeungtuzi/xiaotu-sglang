"""分离 CPU 时间与 GPU 执行时间：hyperconnection._mix_compute 形状 + 纯带宽基线。"""
import time

import torch
import torch.nn.functional as F

dev = "musa"
B, K, N = 1, 10240, 320
x = torch.randn(B, K, device=dev, dtype=torch.bfloat16)
w_down = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
w_up = torch.randn(K, N, device=dev, dtype=torch.bfloat16)


def mix_compute():
    h = x
    m = F.silu(F.linear(h, w_down) / 4)
    m = F.linear(m, w_up)
    m = torch.sigmoid(m)
    m = m.unflatten(-1, (4, K // 4))
    out = (m * h.unflatten(-1, (4, K // 4))).mean(dim=-2)
    return out


def pure_bw():  # 读 13MB 的等价带宽基线
    return w_down.sum() + w_up.sum()


def bench(name, fn, n=50, warm=10):
    for _ in range(warm):
        fn()
    torch.musa.synchronize()
    # CPU-only
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    t1 = time.perf_counter()
    torch.musa.synchronize()
    t2 = time.perf_counter()
    # GPU-side events
    s, e = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
    torch.musa.synchronize()
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.musa.synchronize()
    gpu_ms = s.elapsed_time(e) / n
    print(
        f"{name:26s} cpu={(t1-t0)/n*1e6:8.1f}us  wall={(t2-t0)/n*1e6:8.1f}us  gpu={gpu_ms*1e3:8.1f}us",
        flush=True,
    )


bytes_read = (N * K + K * N) * 2
print(f"weights bytes={bytes_read/1e6:.1f}MB  (bandwidth target at 1TB/s = {bytes_read/1e12*1e6:.1f}us)")
bench("mix_compute (real)", mix_compute)
bench("pure bandwididth read", pure_bw)
bench("single F.linear down", lambda: F.linear(x, w_down))
bench("single F.linear up", lambda: F.linear(F.silu(x[:, :N] / 4), w_up))
