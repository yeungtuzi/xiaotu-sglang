#!/usr/bin/env python3
"""dn v1（每 warp 10 slot 串行） vs v3（topk 并行到 grid）：正确性 + 计时。"""
import ctypes

import torch

lib = ctypes.CDLL("/home/mccuseradmin/s5000/transfer/libqfnmx_moe.so")
U, I32 = ctypes.c_uint64, ctypes.c_int32
lib.qfnmx_moe_dn_run.restype = ctypes.c_int
lib.qfnmx_moe_dn_run.argtypes = [U] * 7 + [I32] * 4
lib.qfnmx_moe_dn_v3_run.restype = ctypes.c_int
lib.qfnmx_moe_dn_v3_run.argtypes = [U] * 8 + [I32] * 3

torch.musa.set_device(0)
dev = "musa"
I, H, topk, M = 640, 2560, 10, 1
E = 512
W = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
S = torch.randint(120, 130, (E, H, I // 32), dtype=torch.uint8, device=dev)
ids = torch.randint(0, E, (M * topk,), dtype=torch.int32, device=dev)
wts = torch.rand(M * topk, dtype=torch.float32, device=dev) * 0.1
act = torch.randn(M * topk, I, dtype=torch.float32, device=dev) * 0.1
o1 = torch.zeros(M, H, dtype=torch.float32, device=dev)
o3 = torch.zeros(M, H, dtype=torch.float32, device=dev)
tmp = torch.zeros(topk, H, dtype=torch.float32, device=dev)
st = torch.musa.current_stream().musa_stream

lib.qfnmx_moe_dn_run(st, act.data_ptr(), W.data_ptr(), S.data_ptr(), ids.data_ptr(),
                     wts.data_ptr(), o1.data_ptr(), I, H, topk, M)
lib.qfnmx_moe_dn_v3_run(st, act.data_ptr(), W.data_ptr(), S.data_ptr(), ids.data_ptr(),
                        wts.data_ptr(), tmp.data_ptr(), o3.data_ptr(), I, H, topk)
torch.musa.synchronize()
d = (o1 - o3).abs()
print(f"v1 vs v3: max|diff|={d.max().item():.6f} rel={(d.max()/o1.abs().max().clamp(min=1e-6)).item():.3e}")


def t(fn, reps=1000):
    for _ in range(20):
        fn()
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / reps * 1000


nb = M * topk * (H * I // 2 + H * I // 32)
tg1 = t(lambda: lib.qfnmx_moe_dn_run(st, act.data_ptr(), W.data_ptr(), S.data_ptr(), ids.data_ptr(),
                                     wts.data_ptr(), o1.data_ptr(), I, H, topk, M))
tg3 = t(lambda: lib.qfnmx_moe_dn_v3_run(st, act.data_ptr(), W.data_ptr(), S.data_ptr(), ids.data_ptr(),
                                        wts.data_ptr(), tmp.data_ptr(), o3.data_ptr(), I, H, topk))
print(f"dn v1: {tg1:6.1f} µs -> {nb/(tg1*1e-6)/1e9:6.1f} GB/s")
print(f"dn v3: {tg3:6.1f} µs -> {nb/(tg3*1e-6)/1e9:6.1f} GB/s")
