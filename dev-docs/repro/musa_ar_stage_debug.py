#!/usr/bin/env python3
"""逐级排查自制 AR 的 flag 协议：4 个阶段，每级单独验证。

阶段 1：kernel 把本 rank 的值写进**映射过来的对端 stage**，host 侧读自己的 stage 验证是否到达；
阶段 2：kernel 把 seq 原子写进**映射过来的对端 flag**，host 侧读自己的 flag 验证；
阶段 3：完整自旋，但**先由 host 把 flag 预置好**（自旋应立即退出）⇒ 验证自旋能正常结束；
阶段 4：真实跨 rank 等待（小 spin 上限 + 外层超时，避免挂死）。

用法：MUSA_VISIBLE_DEVICES=1,2 PYTHONPATH=... python -m torch.distributed.run \
        --nproc_per_node=2 musa_ar_stage_debug.py
"""
import ctypes
import os

import torch
import torch.distributed as dist
import triton
import triton.language as tl

LIB = "/usr/local/musa-4.3.5/lib/libmusart.so"
N = 2560
BLOCK = 256
NBLK = (N + BLOCK - 1) // BLOCK


@triton.jit
def _store_only(mine_ptr, peer_stage_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(mine_ptr + offs, mask=mask)
    peer = peer_stage_ptr.to(tl.pointer_type(tl.float32))
    tl.store(peer + offs, v, mask=mask)


@triton.jit
def _flag_only(peer_flag_ptr, seq):
    peer = peer_flag_ptr.to(tl.pointer_type(tl.int32))
    tl.atomic_xchg(peer, seq, sem="release")


@triton.jit
def _spin_ready(my_flag, seq, SPIN: tl.constexpr):
    got = tl.atomic_add(my_flag, 0, sem="acquire")
    i = 0
    while (got != seq) and (i < SPIN):
        got = tl.atomic_add(my_flag, 0, sem="acquire")
        i += 1
    tl.store(my_flag + 1, i, mask=True)   # 记录迭代次数，便于判断是否空转


def main():
    rank = int(os.environ.get("RANK", "0"))
    lr = int(os.environ.get("LOCAL_RANK", "0"))
    torch.musa.set_device(lr)
    rt = ctypes.CDLL(LIB)
    rt.musaDeviceEnablePeerAccess.restype = ctypes.c_int
    rt.musaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
    rt.musaDeviceEnablePeerAccess(1 - lr, 0)
    dist.init_process_group(backend="mccl")

    class H(ctypes.Structure):
        _fields_ = [("b", ctypes.c_uint8 * 64)]

    rt.musaIpcGetMemHandle.restype = ctypes.c_int
    rt.musaIpcGetMemHandle.argtypes = [ctypes.POINTER(H), ctypes.c_void_p]
    rt.musaIpcOpenMemHandle.restype = ctypes.c_int
    rt.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), H, ctypes.c_uint]

    def get_handle(t):
        h = H()
        assert rt.musaIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(t.data_ptr())) == 0
        return bytes(h.b)

    def open_handle(hb):
        h = H()
        for i, v in enumerate(hb):
            h.b[i] = v
        p = ctypes.c_void_p()
        assert rt.musaIpcOpenMemHandle(ctypes.byref(p), h, 1) == 0
        return int(p.value)

    my_stage = torch.zeros(N, dtype=torch.float32, device="musa")
    my_flag = torch.zeros(2, dtype=torch.int32, device="musa")
    mine = torch.full((N,), float(rank + 1), dtype=torch.float32, device="musa")

    hs = torch.frombuffer(bytearray(get_handle(my_stage)), dtype=torch.uint8).to("musa")
    hf = torch.frombuffer(bytearray(get_handle(my_flag)), dtype=torch.uint8).to("musa")
    ps = torch.zeros(64, dtype=torch.uint8, device="musa")
    pf = torch.zeros(64, dtype=torch.uint8, device="musa")
    peer = 1 - rank
    if rank == 0:
        dist.send(hs, dst=1); dist.send(hf, dst=1)
        dist.recv(ps, src=1); dist.recv(pf, src=1)
    else:
        dist.recv(ps, src=0); dist.recv(pf, src=0)
        dist.send(hs, dst=0); dist.send(hf, dst=0)
    peer_stage = open_handle(bytes(ps.cpu().tolist()))
    peer_flag = open_handle(bytes(pf.cpu().tolist()))

    # ---------- 阶段 1 ----------
    _store_only[(NBLK,)](mine, peer_stage, N=N, BLOCK=BLOCK)
    torch.musa.synchronize()
    dist.barrier()
    torch.musa.synchronize()
    got = float(my_stage[0].item())
    expect = 2.0 if rank == 0 else 1.0
    if rank == 0:
        print(f"[阶段1] peer store 到达: got={got:.1f} expect={expect:.1f} "
              f"{'OK' if abs(got-expect) < 1e-6 else 'FAIL'}", flush=True)

    # ---------- 阶段 2 ----------
    my_flag.zero_()
    dist.barrier()
    _flag_only[(1,)](peer_flag, 7)
    torch.musa.synchronize()
    dist.barrier()
    torch.musa.synchronize()
    f = int(my_flag[0].item())
    if rank == 0:
        print(f"[阶段2] peer flag 到达: flag={f} expect=7 {'OK' if f == 7 else 'FAIL'}", flush=True)

    # ---------- 阶段 3：host 预置 flag，自旋应立即退出 ----------
    my_flag[0] = 9
    torch.musa.synchronize()
    _spin_ready[(1,)](my_flag, 9, SPIN=100000)
    torch.musa.synchronize()
    it = int(my_flag[1].item())
    if rank == 0:
        print(f"[阶段3] 预置 flag 时自旋迭代={it}（应为 0）", flush=True)

    # ---------- 阶段 4：真实跨 rank 等待 ----------
    for seq in (100, 101, 102):
        dist.barrier()
        _flag_only[(1,)](peer_flag, seq)
        _spin_ready[(1,)](my_flag, seq, SPIN=200000)
        torch.musa.synchronize()
        it = int(my_flag[1].item())
        if rank == 0:
            print(f"[阶段4] seq={seq} 自旋迭代={it} {'OK' if it < 200000 else 'TIMEOUT'}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
