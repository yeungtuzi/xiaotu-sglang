#!/usr/bin/env python3
"""最小化：只测自研 AR 的 kernel 在图内的成本（add_local / copy_to_peer 分别 + 合计）。"""
import ctypes
import os

import torch

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libqfnmx_ar2.so")
torch.musa.set_device(0)
lib = ctypes.CDLL(LIB)
lib.qfnmx_ar2_add.restype = ctypes.c_int
lib.qfnmx_ar2_add.argtypes = [ctypes.c_uint64] * 4 + [ctypes.c_int] * 2
lib.qfnmx_ar2_copy.restype = ctypes.c_int
lib.qfnmx_ar2_copy.argtypes = [ctypes.c_uint64] * 4 + [ctypes.c_int] * 3

N, BLOCK = 2560, 256
a = torch.randn(N, dtype=torch.float32, device="musa")
b = torch.zeros(N, dtype=torch.float32, device="musa")
out = torch.zeros(N, dtype=torch.float32, device="musa")
flag = torch.zeros(1, dtype=torch.int32, device="musa")
st = torch.musa.current_stream().musa_stream


def time_graph(fn, rep=100):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        for _ in range(rep):
            fn()
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(10):
        g.replay()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / (10 * rep) * 1000


t_add = time_graph(lambda: lib.qfnmx_ar2_add(st, a.data_ptr(), b.data_ptr(), out.data_ptr(), N, BLOCK))
t_copy = time_graph(lambda: lib.qfnmx_ar2_copy(st, a.data_ptr(), b.data_ptr(), flag.data_ptr(), N, BLOCK, 1))
print(f"add_local 图内 {t_add:.2f} µs ; copy_to_peer(本地) 图内 {t_copy:.2f} µs ; 合计 {t_add + t_copy:.2f} µs")
print("对照 MCCL all_reduce 图内设备时间 43.7 µs/次")
