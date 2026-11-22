#!/usr/bin/env python3
"""单进程：测自研 AR 三个 kernel（copy_to_peer / spin / add）在**图内**的成本。
对端指针指向本地内存（不跨卡），只回答"kernel 侧开销有多大"。
"""
import ctypes
import os

import torch

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libqfnmx_ar2.so")
torch.musa.set_device(0)
ar = ctypes.CDLL(LIB)
ar.qfnmx_ar2_run.restype = ctypes.c_int
ar.qfnmx_ar2_run.argtypes = ([ctypes.c_uint64] * 8) + [ctypes.c_int] * 8

N, BLOCK = 2560, 256
mine = torch.randn(N, dtype=torch.float32, device="musa")
stage = torch.zeros(N, dtype=torch.float32, device="musa")
flag = torch.zeros(1, dtype=torch.int32, device="musa")
out = torch.zeros(N, dtype=torch.float32, device="musa")
iters = torch.zeros(256, dtype=torch.int32, device="musa")
seqs = torch.arange(1, 4097, dtype=torch.int32, device="musa")
stream = torch.musa.current_stream().musa_stream


def call(spin, seq=1):
    return ar.qfnmx_ar2_run(stream, mine.data_ptr(), stage.data_ptr(), stage.data_ptr(),
                            flag.data_ptr(), stage.data_ptr(), out.data_ptr(),
                            seqs.data_ptr(), N, BLOCK, seq, spin, 0,
                            iters.data_ptr(), 0, 0)


def time_graph(rep=100, spin=0):
    for _ in range(3):
        call(spin)
    torch.musa.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        for _ in range(rep):
            call(spin)
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(10):
        g.replay()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / (10 * rep) * 1000


ta = time_graph(spin=0)
flag.fill_(1); torch.musa.synchronize()
tb = time_graph(spin=2000000)
print(f"自研 AR 三内核图内成本: 不等待 {ta:.2f} µs ; 含 flag 检查 {tb:.2f} µs")
print("对照: MCCL all_reduce 图内设备时间 43.7 µs/次")
