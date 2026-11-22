#!/usr/bin/env python3
"""**单进程**双卡验证：B 卡上的 kernel 能否写 A 卡上通过 IPC 映射过来的显存。

单进程排除"两个进程 UVA 地址撞车"的歧义（本次会话踩过）。
用法：MUSA_VISIBLE_DEVICES=0,1 python test_peerstore_local.py
"""
import ctypes

import torch

LIB = "/home/mccuseradmin/s5000/transfer/libqfnmx_ar2.so"
rt = ctypes.CDLL("/usr/local/musa-4.3.5/lib/libmusart.so")


class H(ctypes.Structure):
    _fields_ = [("b", ctypes.c_uint8 * 64)]


rt.musaIpcGetMemHandle.restype = ctypes.c_int
rt.musaIpcGetMemHandle.argtypes = [ctypes.POINTER(H), ctypes.c_void_p]
rt.musaIpcOpenMemHandle.restype = ctypes.c_int
rt.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), H, ctypes.c_uint]
rt.musaDeviceEnablePeerAccess.restype = ctypes.c_int
rt.musaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]

ar = ctypes.CDLL(LIB)
ar.qfnmx_ar2_run.restype = ctypes.c_int
ar.qfnmx_ar2_run.argtypes = ([ctypes.c_uint64] * 8) + [ctypes.c_int] * 5 + [ctypes.c_uint64] + [ctypes.c_int] * 2

N = 256
A, B = 0, 1
torch.musa.set_device(A)
bufA = torch.zeros(N, dtype=torch.float32, device=f"musa:{A}")
flagA = torch.zeros(1, dtype=torch.int32, device=f"musa:{A}")

h = H()
rc_h = rt.musaIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(bufA.data_ptr()))
print(f"get_handle rc={rc_h}")

torch.musa.set_device(B)
rc_p = rt.musaDeviceEnablePeerAccess(A, 0)
p = ctypes.c_void_p()
rc_o = rt.musaIpcOpenMemHandle(ctypes.byref(p), h, 1)
print(f"set_device B: enable_peer rc={rc_p} open rc={rc_o} mapped=0x{(p.value or 0):x}")
mappedA = int(p.value or 0)
torch.musa.set_device(B)   # IPC open 可能切换当前上下文，重新指定

# B 卡上的 kernel 写 A 卡（mapped），同时把 out 写本地
mine = torch.ones(N, dtype=torch.float32, device=f"musa:{B}")
stage_local = torch.zeros(N, dtype=torch.float32, device=f"musa:{B}")
out = torch.zeros(N, dtype=torch.float32, device=f"musa:{B}")
iters = torch.zeros(1, dtype=torch.int32, device=f"musa:{B}")
seqs = torch.arange(1, 9, dtype=torch.int32, device=f"musa:{B}")
stream = torch.musa.current_stream().musa_stream

ar.qfnmx_ar2_run(stream, mine.data_ptr(), stage_local.data_ptr(), mappedA,
                 flagA.data_ptr(), mappedA + 4 * N, out.data_ptr(), seqs.data_ptr(),
                 N, 256, 1, 1, 0, iters.data_ptr(), B, A)
torch.musa.synchronize()

torch.musa.set_device(A)
print(f"A 卡 bufA[0] = {float(bufA[0].item()):.1f} (期望 1.0)")
torch.musa.set_device(B)
print(f"B 卡 out[0]  = {float(out[0].item()):.1f} (期望 1.0)")
