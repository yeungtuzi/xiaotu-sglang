#!/usr/bin/env python3
"""图内空 Triton kernel 的边际成本（Triton launch 会被 torch 正确捕获）。"""
import torch
import triton
import triton.language as tl

torch.musa.set_device(0)


@triton.jit
def noop(X, n):
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(X, 1)


x = torch.zeros(1, dtype=torch.int32, device="musa")


def call():
    noop[(1,)](x, 1, num_warps=8)


def call_many(n):
    for _ in range(n):
        noop[(1,)](x, 1, num_warps=8)


for _ in range(5):
    call()
torch.musa.synchronize()

N = 2000
g = torch.musa.MUSAGraph()
with torch.musa.graph(g):
    call_many(N)
torch.musa.synchronize()
e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
e0.record()
for _ in range(10):
    g.replay()
e1.record()
torch.musa.synchronize()
print(f"图内空 Triton kernel: {e0.elapsed_time(e1)/(10*N)*1000:.3f} µs/kernel (N={N})")

e0.record()
call_many(N)
e1.record()
torch.musa.synchronize()
print(f"eager 连发空 Triton kernel: {e0.elapsed_time(e1)/N*1000:.2f} µs/kernel")
