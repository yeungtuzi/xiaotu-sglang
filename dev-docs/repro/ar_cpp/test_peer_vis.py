#!/usr/bin/env python3
"""跨卡可见性：内核写 vs 拷贝引擎写 × 三种读法（plain/volatile/__ldcg）。"""
import ctypes
import os

import torch
import torch.distributed as dist

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libqfnmx_pv.so")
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
lib = ctypes.CDLL(LIB)
lib.pv_write_run.argtypes = [ctypes.c_uint64] * 4 + [ctypes.c_int] * 2
lib.pv_read_run.argtypes = [ctypes.c_uint64] * 5 + [ctypes.c_int] * 2
lib.pv_memcpy_run.argtypes = [ctypes.c_uint64] * 6 + [ctypes.c_int] * 3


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


N = 256
src = torch.full((N,), float(rank + 10), dtype=torch.float32, device="musa")
my_data = torch.zeros(N, dtype=torch.float32, device="musa")     # 对端会写进来
my_flag = torch.zeros(1, dtype=torch.int32, device="musa")
my_flag_src = torch.full((1,), 777, dtype=torch.int32, device="musa")
dst_out = torch.zeros(N, dtype=torch.float32, device="musa")
flag_out = torch.zeros(1, dtype=torch.int32, device="musa")
st = torch.musa.current_stream().musa_stream

hd = torch.frombuffer(bytearray(gh(my_data)), dtype=torch.uint8).to("musa")
hf = torch.frombuffer(bytearray(gh(my_flag)), dtype=torch.uint8).to("musa")
pd = torch.zeros(64, dtype=torch.uint8, device="musa")
pf = torch.zeros(64, dtype=torch.uint8, device="musa")
if rank == 0:
    dist.send(hd, dst=1); dist.send(hf, dst=1); dist.recv(pd, src=1); dist.recv(pf, src=1)
else:
    dist.recv(pd, src=0); dist.recv(pf, src=0); dist.send(hd, dst=0); dist.send(hf, dst=0)
peer_data = oh(bytes(pd.cpu().tolist()))
peer_flag = oh(bytes(pf.cpu().tolist()))
expect = 3.0 - float(rank + 10) + 10.0  # 对端写的值

for wmode in ("kernel", "memcpy"):
    for rmode, rname in ((0, "plain"), (1, "volatile")):
        my_data.zero_(); my_flag.zero_(); dst_out.zero_(); flag_out.zero_()
        torch.musa.synchronize()
        dist.barrier()
        if wmode == "kernel":
            lib.pv_write_run(st, src.data_ptr(), peer_data, peer_flag, N, 777)
        else:
            lib.pv_memcpy_run(st, src.data_ptr(), peer_data, my_flag_src.data_ptr(),
                              peer_flag, N * 4, 4, lr)
        torch.musa.synchronize()
        dist.barrier()
        lib.pv_read_run(st, my_data.data_ptr(), my_flag.data_ptr(), dst_out.data_ptr(),
                        flag_out.data_ptr(), N, rmode)
        torch.musa.synchronize()
        got = float(dst_out[0])
        exp = float(1 - rank) + 10.0
        print(f"[rank{rank}] write={wmode:7s} read={rname:9s} data0={got:7.2f} "
              f"(期望 {exp:5.2f}) flag={int(flag_out[0])} ok={abs(got - exp) < 1e-3}",
              flush=True)
        dist.barrier()
dist.destroy_process_group()
