"""MUSA 上单次算子/内核启动的固定成本（CPU 侧）。"""
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

dev = "musa"


@triton.jit
def _noop(x_ptr, N):
    pid = tl.program_id(0)
    if pid < N:
        tl.store(x_ptr + pid, tl.load(x_ptr + pid))


def bench(name, fn, n=300, warm=30):
    for _ in range(warm):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    t1 = time.perf_counter()  # CPU-only (no sync)
    torch.musa.synchronize()
    t2 = time.perf_counter()
    print(
        f"{name:34s} cpu={((t1-t0)/n)*1e6:7.1f}us/op  wall={((t2-t0)/n)*1e6:7.1f}us/op",
        flush=True,
    )


a = torch.randn(1, 2560, device=dev, dtype=torch.bfloat16)
b = torch.randn(1, 2560, device=dev, dtype=torch.bfloat16)
w = torch.randn(2560, 2560, device=dev, dtype=torch.bfloat16)
x1 = torch.zeros(32, device=dev)
x2 = torch.zeros(64, device=dev)

bench("torch.add (1x2560 bf16)", lambda: a + b)
bench("torch.mul", lambda: a * b)
bench("F.linear (1x2560 @ 2560x2560)", lambda: F.linear(a, w))
bench("torch.sigmoid", lambda: torch.sigmoid(a))
bench("torch.cat 2x(1x2560)", lambda: torch.cat([a, b], dim=-1))
bench("tensor.unflatten", lambda: a.unflatten(-1, (4, 640)))
bench("tensor.view", lambda: a.view(1, 4, 640))
bench("torch.empty", lambda: torch.empty(1, 2560, device=dev))
bench("custom triton launch (32 elems)", lambda: _noop[(32,)](x1, 32))
bench("custom triton launch (64 elems)", lambda: _noop[(64,)](x2, 64))
