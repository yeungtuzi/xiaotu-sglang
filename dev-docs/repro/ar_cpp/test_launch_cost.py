#!/usr/bin/env python3
"""标定 MUSA 图内 kernel 的固定开销（空 kernel）与 10us 级 kernel 的成本。"""
import ctypes

import torch

lib = ctypes.CDLL("/home/mccuseradmin/s5000/transfer/libqfnmx_empty.so")
U, I32 = ctypes.c_uint64, ctypes.c_int32
lib.qfnmx_empty_run.restype = ctypes.c_int
lib.qfnmx_empty_run.argtypes = [U, I32]
lib.qfnmx_tiny_run.restype = ctypes.c_int
lib.qfnmx_tiny_run.argtypes = [U, U, I32, I32]

torch.musa.set_device(0)
st = torch.musa.current_stream().musa_stream
buf = torch.zeros(1280, dtype=torch.float32, device="musa")

N = 1000
# eager
torch.musa.synchronize()
e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
e0.record()
lib.qfnmx_empty_run(st, N)
e1.record()
torch.musa.synchronize()
print(f"eager 空 kernel: {e0.elapsed_time(e1)/N*1000:.2f} µs/个")

# graph
g = torch.musa.MUSAGraph()
s = torch.musa.Stream()
with torch.musa.stream(s):
    lib.qfnmx_empty_run(st, N)
torch.musa.synchronize()
with torch.musa.graph(g):
    lib.qfnmx_empty_run(st, N)
torch.musa.synchronize()
e0.record()
for _ in range(5):
    g.replay()
e1.record()
torch.musa.synchronize()
print(f"graph 空 kernel: {e0.elapsed_time(e1)/5/N*1000:.2f} µs/个")

# 一个 10us 级 kernel（1280 元素）在图内的成本
g2 = torch.musa.MUSAGraph()
with torch.musa.stream(s):
    lib.qfnmx_tiny_run(st, buf.data_ptr(), 1280, 10)
torch.musa.synchronize()
with torch.musa.graph(g2):
    lib.qfnmx_tiny_run(st, buf.data_ptr(), 1280, 10)
torch.musa.synchronize()
e0.record()
for _ in range(50):
    g2.replay()
e1.record()
torch.musa.synchronize()
print(f"graph 小 kernel(1280 元素): {e0.elapsed_time(e1)/50*1000:.2f} µs/个")
