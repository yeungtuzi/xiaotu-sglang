#!/usr/bin/env python3
"""图内空 kernel 的边际成本（= 每个小 kernel 的固定开销），对比不同 thread 数。"""
import ctypes
import os

import torch

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libqfnmx_lat.so")
torch.musa.set_device(0)
lib = ctypes.CDLL(LIB)
lib.noop_run.argtypes = [ctypes.c_uint64] * 2 + [ctypes.c_int]
lib.noop_run_many.argtypes = [ctypes.c_uint64] * 2 + [ctypes.c_int] * 2
st = torch.musa.current_stream().musa_stream
out = torch.zeros(1, dtype=torch.int32, device="musa")


def time_many(n, nthr, reps=10):
    lib.noop_run_many(st, out.data_ptr(), nthr, n)
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(reps):
        lib.noop_run_many(st, out.data_ptr(), nthr, n)
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / (reps * n) * 1000


for nthr in (32, 256, 1024):
    t1 = time_many(1, nthr)
    t1000 = time_many(1000, nthr)
    print(f"threads={nthr:5d}: 单次 {t1:6.2f} µs ; 1000 个连发 {t1000:6.2f} µs/kernel")
