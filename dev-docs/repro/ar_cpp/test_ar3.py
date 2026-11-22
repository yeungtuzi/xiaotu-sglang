#!/usr/bin/env python3
"""验证 qfnmx_ar3 的 IPC all-reduce：正确性 + 图内重复回放 + 设备时间。"""
import ctypes
import os

import torch
import torch.distributed as dist

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libqfnmx_ar3.so")
rt = ctypes.CDLL("/usr/local/musa-4.3.5/lib/libmusart.so")


class H(ctypes.Structure):
    _fields_ = [("b", ctypes.c_uint8 * 64)]


rank = int(os.environ.get("RANK", "0"))
lr = int(os.environ.get("LOCAL_RANK", "0"))
torch.musa.set_device(lr)
rt.musaDeviceEnablePeerAccess.restype = ctypes.c_int
rt.musaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
print(f"[rank{rank}] peer_access rc={rt.musaDeviceEnablePeerAccess(1 - lr, 0)}", flush=True)
dist.init_process_group(backend="mccl", device_id=torch.device(f"musa:{lr}"))

rt.musaIpcGetMemHandle.restype = ctypes.c_int
rt.musaIpcGetMemHandle.argtypes = [ctypes.POINTER(H), ctypes.c_void_p]
rt.musaIpcOpenMemHandle.restype = ctypes.c_int
rt.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), H, ctypes.c_uint]

lib = ctypes.CDLL(LIB)
lib.qfnmx_ar3_run.restype = ctypes.c_int
lib.qfnmx_ar3_run.argtypes = [ctypes.c_uint64] * 8 + [ctypes.c_int] * 2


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


N = 2560
mine = torch.full((N,), float(rank + 1), dtype=torch.bfloat16, device="musa")
peer_recv = torch.zeros(N, dtype=torch.bfloat16, device="musa")
my_flag = torch.zeros(1, dtype=torch.int32, device="musa")
send_seq = torch.zeros(1, dtype=torch.int32, device="musa")
seen = torch.zeros(1, dtype=torch.int32, device="musa")
out = torch.zeros(N, dtype=torch.bfloat16, device="musa")

hs = torch.frombuffer(bytearray(gh(peer_recv)), dtype=torch.uint8).to("musa")
hf = torch.frombuffer(bytearray(gh(my_flag)), dtype=torch.uint8).to("musa")
ps = torch.zeros(64, dtype=torch.uint8, device="musa")
pf = torch.zeros(64, dtype=torch.uint8, device="musa")
if rank == 0:
    dist.send(hs, dst=1); dist.send(hf, dst=1); dist.recv(ps, src=1); dist.recv(pf, src=1)
else:
    dist.recv(ps, src=0); dist.recv(pf, src=0); dist.send(hs, dst=0); dist.send(hf, dst=0)
peer_recv_p = oh(bytes(ps.cpu().tolist()))
peer_flag_p = oh(bytes(pf.cpu().tolist()))
stream = torch.musa.current_stream().musa_stream

ref = mine.clone().float() + (3.0 - float(rank + 1))  # 1+2 = 3


def call():
    lib.qfnmx_ar3_run(stream, mine.data_ptr(), peer_recv_p, my_flag.data_ptr(), peer_flag_p,
                      send_seq.data_ptr(), seen.data_ptr(), out.data_ptr(), N, 4000000)


call()
torch.musa.synchronize()
ok1 = bool((out.float() == ref).all().item())
dist.barrier()

# 图内连续 100 次
g = torch.musa.MUSAGraph()
with torch.musa.graph(g):
    for _ in range(100):
        call()
torch.musa.synchronize()
e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
e0.record()
for _ in range(10):
    g.replay()
e1.record()
torch.musa.synchronize()
us = e0.elapsed_time(e1) / (10 * 100) * 1000
ok2 = bool((out.float() == ref).all().item())
print(f"[rank{rank}] ok={ok1}/{ok2} out0={float(out[0]):.3f} ref0={float(ref[0]):.3f} "
      f"send_seq={int(send_seq[0])} my_flag={int(my_flag[0])} seen={int(seen[0])} "
      f"peer_recv0={float(peer_recv[0]):.3f}", flush=True)
if rank == 0:
    print(f"单次正确 ok={ok1} ; 图内 1000 次后正确 ok={ok2} ; 图内 {us:.2f} µs/次", flush=True)
dist.destroy_process_group()
