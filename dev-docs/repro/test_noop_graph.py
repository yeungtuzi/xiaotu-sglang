#!/usr/bin/env python3
"""图内空 kernel 的边际成本（capture 1000 个后 replay），对比 eager。"""
import ctypes
import os

import torch

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libqfnmx_lat.so")
torch.musa.set_device(0)
lib = ctypes.CDLL(LIB)
lib.noop_run_many.argtypes = [ctypes.c_uint64] * 2 + [ctypes.c_int] * 2
st = torch.musa.current_stream().musa_stream
out = torch.zeros(1, dtype=torch.int32, device="musa")

N = 1000
lib.noop_run_many(st, out.data_ptr(), 256, 10)
torch.musa.synchronize()
g = torch.musa.MUSAGraph()
with torch.musa.graph(g):
    lib.noop_run_many(st, out.data_ptr(), 256, N)
torch.musa.synchronize()
e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
e0.record()
for _ in range(10):
    g.replay()
e1.record()
torch.musa.synchronize()
us = e0.elapsed_time(e1) / (10 * N) * 1000
print(f"图内空 kernel: {us:.2f} µs/kernel（{N} 个/图，replay 10 次）")
print("对照 eager 连发: 3.70-3.82 µs/kernel")
