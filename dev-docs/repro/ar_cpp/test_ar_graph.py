#!/usr/bin/env python3
"""测自研 IPC AR 的**图内设备时间**（capture 100 次），对标 MCCL 的 43.7 µs。

两个变体：
  A) spin_limit=0（不等待）：只测"写对端 + 相加"的数据通路成本 = 硬下限
  B) 正常等待（flag 已提前置位，不会真的阻塞）：测含 flag 检查的成本
"""
import ctypes
import os

import torch
import torch.distributed as dist

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libqfnmx_ar2.so")
rt = ctypes.CDLL("/usr/local/musa-4.3.5/lib/libmusart.so")


class H(ctypes.Structure):
    _fields_ = [("b", ctypes.c_uint8 * 64)]


rank = int(os.environ.get("RANK", "0"))
lr = int(os.environ.get("LOCAL_RANK", "0"))
torch.musa.set_device(lr)
rt.musaDeviceEnablePeerAccess.restype = ctypes.c_int
rt.musaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
rt.musaDeviceEnablePeerAccess(1 - lr, 0)
dist.init_process_group(backend="mccl", device_id=torch.device(f"musa:{lr}"))

rt.musaIpcGetMemHandle.restype = ctypes.c_int
rt.musaIpcGetMemHandle.argtypes = [ctypes.POINTER(H), ctypes.c_void_p]
rt.musaIpcOpenMemHandle.restype = ctypes.c_int
rt.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), H, ctypes.c_uint]

ar = ctypes.CDLL(LIB)
ar.qfnmx_ar2_run.restype = ctypes.c_int
ar.qfnmx_ar2_run.argtypes = ([ctypes.c_uint64] * 8) + [ctypes.c_int] * 8


def gh(t):
    h = H()
    assert rt.musaIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(t.data_ptr())) == 0
    return bytes(h.b)


def oh(hb):
    h = H()
    for i, v in enumerate(hb):
        h.b[i] = v
    p = ctypes.c_void_p()
    assert rt.musaIpcOpenMemHandle(ctypes.byref(p), h, 1) == 0
    return int(p.value)


N, BLOCK = 2560, 256
mine = torch.full((N,), float(rank + 1), dtype=torch.float32, device="musa")
my_stage = torch.zeros(N, dtype=torch.float32, device="musa")
my_flag = torch.zeros(1, dtype=torch.int32, device="musa")
out = torch.zeros(N, dtype=torch.float32, device="musa")
iters = torch.zeros(256, dtype=torch.int32, device="musa")
seqs = torch.arange(1, 4097, dtype=torch.int32, device="musa")

hs = torch.frombuffer(bytearray(gh(my_stage)), dtype=torch.uint8).to("musa")
hf = torch.frombuffer(bytearray(gh(my_flag)), dtype=torch.uint8).to("musa")
ps = torch.zeros(64, dtype=torch.uint8, device="musa")
pf = torch.zeros(64, dtype=torch.uint8, device="musa")
if rank == 0:
    dist.send(hs, dst=1); dist.send(hf, dst=1); dist.recv(ps, src=1); dist.recv(pf, src=1)
else:
    dist.recv(ps, src=0); dist.recv(pf, src=0); dist.send(hs, dst=0); dist.send(hf, dst=0)
peer_stage = oh(bytes(ps.cpu().tolist()))
peer_flag = oh(bytes(pf.cpu().tolist()))
stream = torch.musa.current_stream().musa_stream


def call(seq, spin):
    return ar.qfnmx_ar2_run(stream, mine.data_ptr(), my_stage.data_ptr(), peer_stage,
                            my_flag.data_ptr(), peer_flag, out.data_ptr(),
                            seqs.data_ptr(), N, BLOCK, seq, spin, 0,
                            iters.data_ptr(), lr, 1 - lr)


def time_graph(rep=100, spin=0, seq=1):
    for _ in range(3):
        call(seq, spin)
    torch.musa.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        for _ in range(rep):
            call(seq, spin)
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(10):
        g.replay()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / (10 * rep) * 1000


# A) 不等待
ta = time_graph(spin=0)
# B) 等待（flag 已置位成 seq=1，实际不会阻塞）
my_flag.fill_(1)
torch.musa.synchronize()
dist.barrier()
tb = time_graph(spin=2000000, seq=1)
if rank == 0:
    print(f"自研 AR 图内设备时间: 不等待 {ta:.2f} µs/次 ; 含 flag 检查 {tb:.2f} µs/次", flush=True)
    print(f"对照 MCCL all_reduce 图内设备时间: 43.7 µs/次", flush=True)
dist.destroy_process_group()
