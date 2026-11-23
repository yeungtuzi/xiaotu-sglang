#!/usr/bin/env python3
"""单进程双卡：普通 buffer vs 对称窗口注册(mcclCommWindowRegister) 的 5 KB all-reduce 延迟。

MCCL 2.11.4 里 MTLS（MTLink Sharp）的入口是 mcclCommWindowRegister。
运行：MUSA_VISIBLE_DEVICES=1,2 python mccl_win_lat.py
"""
import ctypes

import torch

LIB = ctypes.CDLL("libmccl.so")
mcclFloat, mcclSum = 7, 0

LIB.mcclCommInitAll.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
                                ctypes.POINTER(ctypes.c_int)]
LIB.mcclCommInitAll.restype = ctypes.c_int
LIB.mcclAllReduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                              ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
LIB.mcclAllReduce.restype = ctypes.c_int
LIB.mcclCommWindowRegister.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                       ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
LIB.mcclCommWindowRegister.restype = ctypes.c_int
LIB.mcclMemAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
LIB.mcclMemAlloc.restype = ctypes.c_int

NDEV = 2
comms = (ctypes.c_void_p * NDEV)()
devlist = (ctypes.c_int * NDEV)(0, 1)
rc = LIB.mcclCommInitAll(comms, NDEV, devlist)
print(f"mcclCommInitAll rc={rc} comms={[comms[i] for i in range(NDEV)]}")
assert rc == 0

N = 2560  # bf16 → 5 KB
xs = [torch.randn(N, dtype=torch.bfloat16, device=f"musa:{i}") for i in range(NDEV)]
ys = [torch.zeros(N, dtype=torch.bfloat16, device=f"musa:{i}") for i in range(NDEV)]
streams = [torch.musa.Stream(device=f"musa:{i}") for i in range(NDEV)]


def ar(i):
    torch.musa.set_device(i)  # MCCL 需要当前设备与 comm 一致
    r = LIB.mcclAllReduce(ctypes.c_void_p(xs[i].data_ptr()), ctypes.c_void_p(ys[i].data_ptr()),
                          N // 2, mcclFloat, mcclSum, comms[i], streams[i].musa_stream)
    assert r == 0, f"allreduce rc={r} dev={i}"


def bench(label, iters=200):
    for _ in range(20):
        for i in range(NDEV):
            ar(i)
    torch.musa.synchronize()
    e0 = torch.musa.Event(enable_timing=True)
    e1 = torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        for i in range(NDEV):
            ar(i)
    e1.record()
    torch.musa.synchronize()
    us = e0.elapsed_time(e1) / iters * 1000
    print(f"{label:44s} {us:8.1f} us/call")


# 数值验证：rank0 填 0、rank1 填 1，AR(sum) 后应全为 1
for i in range(NDEV):
    xs[i].fill_(float(i))
    ys[i].zero_()
for i in range(NDEV):
    ar(i)
for i in range(NDEV):
    torch.musa.synchronize(i)
vals = [ys[i].float().mean().item() for i in range(NDEV)]
print(f"数值验证 all-reduce(sum): dev0={vals[0]:.4f} dev1={vals[1]:.4f} （期望 1.0/1.0）")
for i in range(NDEV):
    xs[i].normal_()

print("=== 5 KB all-reduce（单进程驱动两张卡）===")
bench("普通 torch 张量, 未注册")

# 对称窗口注册（每张卡各自的 send/recv 都注册）
wins = {}
ok = True
for i in range(NDEV):
    for t in (xs[i], ys[i]):
        w = ctypes.c_void_p()
        r = LIB.mcclCommWindowRegister(comms[i], ctypes.c_void_p(t.data_ptr()),
                                       t.numel() * 2, ctypes.byref(w), 0)
        if r != 0:
            ok = False
        else:
            wins[(i, t.data_ptr())] = w
print("对称窗口注册(torch 张量):", "成功" if ok else "失败（需 mcclMemAlloc/VMM 缓冲）")
if ok:
    bench("torch 张量 + 对称窗口注册")

# mcclMemAlloc 分配的缓冲（VMM，MTLS 要求）
try:
    sb, rb = [], []
    for i in range(NDEV):
        s = ctypes.c_void_p()
        r = ctypes.c_void_p()
        assert LIB.mcclMemAlloc(ctypes.byref(s), N * 2) == 0
        assert LIB.mcclMemAlloc(ctypes.byref(r), N * 2) == 0
        sb.append(s)
        rb.append(r)
    print("mcclMemAlloc ok")
except Exception as e:
    print("mcclMemAlloc 不可用:", e)
