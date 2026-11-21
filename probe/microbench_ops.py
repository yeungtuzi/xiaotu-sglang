"""MUSA 微基准：小算子/小集合通信的单次代价（判断是否 launch-latency bound）。"""
import time

import torch
import torchada  # noqa: F401

dev = torch.device("musa:0")
N = 500


def bench(name, fn, n=N):
    for _ in range(20):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.musa.synchronize()
    wall = (time.perf_counter() - t0) / n * 1e6
    # 设备侧：整段事件的耗时
    e0 = torch.musa.Event(enable_timing=True)
    e1 = torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.musa.synchronize()
    gpu = e0.elapsed_time(e1) / n * 1e3
    print(f"{name:38s} wall={wall:8.1f} us/op  gpu={gpu:8.1f} us/op")


i1 = torch.zeros(1, dtype=torch.int32, device=dev)
bf1 = torch.zeros(1, dtype=torch.bfloat16, device=dev)
bf2560 = torch.zeros(2560, dtype=torch.bfloat16, device=dev)
bf1m = torch.zeros(1 << 20, dtype=torch.bfloat16, device=dev)
x = torch.randn(1, 2560, device=dev, dtype=torch.bfloat16)
w = torch.randn(2560, 2560, device=dev, dtype=torch.bfloat16)

bench("noop (python pass)", lambda: None)
bench("fill_ int32[1]", lambda: i1.fill_(0))
bench("zero_ int32[1]", lambda: i1.zero_())
bench("fill_ bf16[1]", lambda: bf1.fill_(0))
bench("fill_ bf16[2560]", lambda: bf2560.fill_(0))
bench("fill_ bf16[1M]", lambda: bf1m.fill_(0))
bench("zeros(1,int32) alloc+fill", lambda: torch.zeros(1, dtype=torch.int32, device=dev))
bench("add_ bf16[1,2560] scalar", lambda: x.add_(1.0))
bench("copy_ bf16[2560]", lambda: bf2560.copy_(x[0]))
bench("mm bf16 [1,2560]x[2560,2560]", lambda: torch.mm(x, w))
print("MICROBENCH_DONE", flush=True)
