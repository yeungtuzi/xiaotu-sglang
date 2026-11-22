#!/usr/bin/env python3
"""图内每 kernel 的固定成本：capture N 个 tiny kernel，看 replay 时间如何随 N 增长。

若斜率 ~1-2 µs ⇒ kernel 数量不是主要成本；若 ~20-30 µs ⇒ 必须做算子融合。
"""
import ctypes

import torch

lib = ctypes.CDLL("/home/mccuseradmin/s5000/transfer/libqfnmx_empty.so")
U, I32 = ctypes.c_uint64, ctypes.c_int32
lib.qfnmx_tiny_run.restype = ctypes.c_int
lib.qfnmx_tiny_run.argtypes = [U, U, I32, I32]

torch.musa.set_device(0)
dev = "musa"
buf = torch.ones(1280, dtype=torch.float32, device=dev)
st = torch.musa.current_stream().musa_stream


def call():
    lib.qfnmx_tiny_run(st, buf.data_ptr(), 1280, 10)


def time_graph(fn, rep=1, reps=20):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        fn()
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(reps):
        g.replay()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / reps * 1000


def chain(n):
    def f():
        for _ in range(n):
            call()

    return f


t1 = time_graph(chain(1))
tn = {}
for n in (10, 100, 400):
    tn[n] = time_graph(chain(n))
slope = (tn[400] - tn[100]) / 300.0
print(f"1 kernel: {t1:7.1f} µs")
for n, t in tn.items():
    print(f"chain {n:4d}: {t:8.1f} µs  (每 kernel {t/n:6.2f} µs)")
print(f"边际成本（100→400）: {slope:5.2f} µs/kernel")
