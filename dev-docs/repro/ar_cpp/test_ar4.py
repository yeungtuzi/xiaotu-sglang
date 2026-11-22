#!/usr/bin/env python3
"""拷贝引擎写对端 + 内核自旋(设备态 seq) 的 AR：正确性 + 图捕获可行性。
两进程直起（RANK/LOCAL_RANK/MASTER_ADDR/PORT 由外部给），不经 torchrun，便于看真实报错。
"""
import ctypes
import os
import traceback

import torch
import torch.distributed as dist

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libqfnmx_ar4.so")
rt = ctypes.CDLL("/usr/local/musa-4.3.5/lib/libmusart.so")


class H(ctypes.Structure):
    _fields_ = [("b", ctypes.c_uint8 * 64)]


rank = int(os.environ["RANK"])
lr = int(os.environ["LOCAL_RANK"])
torch.musa.set_device(lr)
rt.musaDeviceEnablePeerAccess.restype = ctypes.c_int
rt.musaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
rc = rt.musaDeviceEnablePeerAccess(1 - lr, 0)
dist.init_process_group(backend="mccl", device_id=torch.device(f"musa:{lr}"))
rt.musaIpcGetMemHandle.restype = ctypes.c_int
rt.musaIpcGetMemHandle.argtypes = [ctypes.POINTER(H), ctypes.c_void_p]
rt.musaIpcOpenMemHandle.restype = ctypes.c_int
rt.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), H, ctypes.c_uint]
lib = ctypes.CDLL(LIB)
lib.ar4_wait_add_run.argtypes = [ctypes.c_uint64] * 6 + [ctypes.c_int] * 2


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
peer_buf = torch.zeros(N, dtype=torch.bfloat16, device="musa")   # 对端会拷进来
my_flag = torch.zeros(1, dtype=torch.int32, device="musa")
flag_src = torch.zeros(1, dtype=torch.int32, device="musa")
seen = torch.zeros(1, dtype=torch.int32, device="musa")
out = torch.zeros(N, dtype=torch.bfloat16, device="musa")
st = torch.musa.current_stream().musa_stream

hd = torch.frombuffer(bytearray(gh(peer_buf)), dtype=torch.uint8).to("musa")
hf = torch.frombuffer(bytearray(gh(my_flag)), dtype=torch.uint8).to("musa")
pd = torch.zeros(64, dtype=torch.uint8, device="musa")
pf = torch.zeros(64, dtype=torch.uint8, device="musa")
if rank == 0:
    dist.send(hd, dst=1); dist.send(hf, dst=1); dist.recv(pd, src=1); dist.recv(pf, src=1)
else:
    dist.recv(pd, src=0); dist.recv(pf, src=0); dist.send(hd, dst=0); dist.send(hf, dst=0)
peer_data_p = oh(bytes(pd.cpu().tolist()))
peer_flag_p = oh(bytes(pf.cpu().tolist()))


def seq_bump():
    """设备态自增：flag_src += 1（用 torch 在图里也可捕获）"""
    flag_src.add_(1)


def ar_once():
    seq_bump()                                   # 我的序号 +1
    # 拷贝引擎写对端：数据 + flag（用 ctypes 发起，验证图里能否捕获）
    st_cur = torch.musa.current_stream().musa_stream  # 必须在捕获作用域内解析
    rc1 = lib.ar4_copy(st_cur, mine.data_ptr(), peer_data_p, flag_src.data_ptr(), peer_flag_p,
                       N * 2, 4, lr)
    rc2 = lib.ar4_wait_add_run(st_cur, mine.data_ptr(), peer_buf.data_ptr(), out.data_ptr(),
                               my_flag.data_ptr(), seen.data_ptr(), N, 40000000)
    if rank == 0:
        print(f"[dbg] rc_copy={rc1} rc_wait={rc2} mine0={float(mine[0])} "
              f"flag_src={int(flag_src[0])} my_flag={int(my_flag[0])}", flush=True)


lib.ar4_copy.argtypes = [ctypes.c_uint64] * 5 + [ctypes.c_int] * 3
ref = mine.clone().float() + (3.0 - float(rank + 1))
try:
    ar_once()
    torch.musa.synchronize()
    got = float(out[0])
    print(f"[rank{rank}] peer_access={rc} single: out0={got:.2f} ref={float(ref[0]):.2f} "
          f"ok={abs(got-float(ref[0]))<1e-2} flag={int(my_flag[0])} seen={int(seen[0])}",
          flush=True)
    dist.barrier()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        for _ in range(100):
            ar_once()
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(10):
        g.replay()
    e1.record()
    torch.musa.synchronize()
    us = e0.elapsed_time(e1) / (10 * 100) * 1000
    got = float(out[0])
    print(f"[rank{rank}] graph: out0={got:.2f} ok={abs(got-float(ref[0]))<1e-2} "
          f"{us:.2f} us/call flag={int(my_flag[0])} seen={int(seen[0])}", flush=True)
except Exception:
    print(f"[rank{rank}] EXCEPTION:\n{traceback.format_exc()}", flush=True)
dist.destroy_process_group()
