#!/usr/bin/env python3
"""图捕获兼容性：ctypes kernel / Triton kernel / peer memcpy，**在捕获作用域内解析 stream**。
单进程（peer memcpy 写本地地址，只测"能否被捕获"）。
"""
import ctypes
import os

import torch
import triton
import triton.language as tl

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "/home/mccuseradmin/s5000/transfer/ar_cpp/libqfnmx_lat.so")
torch.musa.set_device(0)
lib = ctypes.CDLL(LIB)
lib.noop_run_many.argtypes = [ctypes.c_uint64] * 2 + [ctypes.c_int] * 2
lib.noop_run.argtypes = [ctypes.c_uint64] * 2 + [ctypes.c_int]

out = torch.zeros(1, dtype=torch.int32, device="musa")
N = 500


def cur():
    return torch.musa.current_stream().musa_stream


@triton.jit
def tl_noop(X):
    tl.store(X, 7)


def call_ctypes():
    lib.noop_run_many(cur(), out.data_ptr(), 256, N)


def call_triton():
    for _ in range(N):
        tl_noop[(1,)](out, num_warps=4)


def time_graph(fn, label):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    try:
        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g):
            fn()
        torch.musa.synchronize()
        e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
        e0.record()
        for _ in range(10):
            g.replay()
        e1.record()
        torch.musa.synchronize()
        us = e0.elapsed_time(e1) / (10 * N) * 1000
        print(f"{label:22s}: 图内 {us:.3f} µs/kernel", flush=True)
    except Exception as e:
        print(f"{label:22s}: 捕获失败 {str(e)[:100]}", flush=True)


time_graph(call_ctypes, "ctypes kernel (stream 内解析)")
time_graph(call_triton, "Triton kernel")
# memcpy: 用 musaMemcpyAsync D2D 模拟 peer 拷贝（同设备）
lib.memcpy_run.argtypes = [ctypes.c_uint64] * 3 + [ctypes.c_int]
def call_memcpy():
    lib.memcpy_run(cur(), out.data_ptr(), out.data_ptr(), 4)
try:
    time_graph(lambda: [lib.memcpy_run(cur(), out.data_ptr(), out[0:1].data_ptr(), 4) for _ in range(N)], "memcpy D2D")
except Exception as e:
    print("memcpy:", str(e)[:120])
