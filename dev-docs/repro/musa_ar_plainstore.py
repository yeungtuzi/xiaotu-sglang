#!/usr/bin/env python3
"""最后一招：flag 用**普通 volatile store** 而不是 atomic（MUSA Triton 对映射内存的 atomic 无效）。

已验证（musa_ar_stage_debug.py）：
  * 普通 `tl.store` 写到 IPC 映射的对端显存 —— **有效**（阶段1 OK）；
  * `tl.atomic_xchg` 写到映射内存 —— **静默无效**（阶段2 FAIL）。

本脚本用纯 store/volatile load 实现 flag 握手，并连续跑 300 次与 MCCL 对拍。
若 300/300 逐位一致，则说明"写序"在实践中可靠，可以进入集成评估。
"""
import ctypes
import os
import time

import torch
import torch.distributed as dist
import triton
import triton.language as tl

LIB = "/usr/local/musa-4.3.5/lib/libmusart.so"
N = 2560
BLOCK = 256
NBLK = (N + BLOCK - 1) // BLOCK


@triton.jit
def _ar(mine_ptr, my_stage, peer_stage_ptr, my_flag, peer_flag_ptr, out_ptr, seq,
        N: tl.constexpr, BLOCK: tl.constexpr, SPIN: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    peer_stage = peer_stage_ptr.to(tl.pointer_type(tl.float32))
    peer_flag = peer_flag_ptr.to(tl.pointer_type(tl.int32))

    v = tl.load(mine_ptr + offs, mask=mask)
    tl.store(peer_stage + offs, v, mask=mask)      # 数据先写
    tl.debug_barrier()                             # 本块内同步
    if pid == 0:
        tl.store(peer_flag + pid, seq)             # 普通 store 置位
    tl.debug_barrier()

    if pid == 0:
        got = tl.load(my_flag + pid, volatile=True)
        i = 0
        while (got != seq) and (i < SPIN):
            got = tl.load(my_flag + pid, volatile=True)
            i += 1
    tl.debug_barrier()

    pv = tl.load(my_stage + offs, mask=mask, volatile=True)
    tl.store(out_ptr + offs, v + pv, mask=mask)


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

    g = torch.Generator(device="cpu")
    g.manual_seed(7)
    base = torch.randn(N, generator=g).to(torch.bfloat16).to("musa")
    mine = (base.float() * (rank + 1)).contiguous()
    ref = mine.clone()
    dist.all_reduce(ref)                      # MCCL 参考

    my_stage = torch.zeros(N, dtype=torch.float32, device="musa")
    my_flag = torch.zeros(2, dtype=torch.int32, device="musa")
    out = torch.zeros(N, dtype=torch.float32, device="musa")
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

    def run(seq):
        _ar[(NBLK,)](mine, my_stage, peer_stage, my_flag, peer_flag, out, seq,
                     N=N, BLOCK=BLOCK, SPIN=500000)

    bad = 0
    ts = []
    for t in range(1, 301):
        dist.barrier()
        t0 = time.perf_counter()
        run(t)
        torch.musa.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6)
        if not bool((out == ref).all().item()):
            bad += 1
        my_stage.zero_()
    ts.sort()
    if rank == 0:
        print(f"mismatch={bad}/300  latency min {ts[0]:.1f} p50 {ts[len(ts)//2]:.1f} max {ts[-1]:.1f} µs "
              f"(含 dist.barrier)", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
