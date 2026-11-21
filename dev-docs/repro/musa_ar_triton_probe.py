#!/usr/bin/env python3
"""可行性探针 2：Triton 写的 TP=2 all-reduce（**按块 flag + acquire/release**）。

协议（每个 rank，按块 b 独立）：
  1) 把本 rank 贡献的第 b 块写到**对端** staging 的第 b 块；
  2) `tl.debug_barrier()` 保证本块所有线程的写已发出；
  3) `atomic_xchg(对端 flag[b], seq, sem="release")` —— 通知对端"这一块好了"；
  4) `atomic_add(自己 flag[b], 0, sem="acquire")` 自旋等对端置位（带上限防死锁）；
  5) 读自己 staging 的第 b 块（volatile）+ 本地贡献 => 输出。

与上一版的关键差别：flag **按块**（上一版只由 block 0 置位，其它块可能还没写完），
并且显式给 acquire/release 语义。

用法：MUSA_VISIBLE_DEVICES=1,2 PYTHONPATH=... python -m torch.distributed.run \
        --nproc_per_node=2 musa_ar_triton_probe.py
"""
import ctypes
import os
import time

import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _ar_kernel(
    mine_ptr,
    my_stage,
    peer_stage_ptr,
    my_flag,
    peer_flag_ptr,
    out_ptr,
    seq,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    SPIN_LIMIT: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    peer_stage = peer_stage_ptr.to(tl.pointer_type(tl.float32))
    peer_flag = peer_flag_ptr.to(tl.pointer_type(tl.int32))

    val = tl.load(mine_ptr + offs, mask=mask)
    tl.store(peer_stage + offs, val, mask=mask)          # 1) 写到对端
    tl.debug_barrier()                                   # 2) 本块写完成
    tl.atomic_xchg(peer_flag + pid, seq, sem="release")  # 3) 置位（release）
    # 4) 自旋等对端
    got = tl.atomic_add(my_flag + pid, 0, sem="acquire")
    i = 0
    while (got != seq) and (i < SPIN_LIMIT):
        got = tl.atomic_add(my_flag + pid, 0, sem="acquire")
        i += 1
    tl.debug_barrier()
    peer_val = tl.load(my_stage + offs, mask=mask, volatile=True)   # 5) 读对端写来的
    tl.store(out_ptr + offs, val + peer_val, mask=mask)


def main():
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.musa.set_device(local_rank)
    rt = ctypes.CDLL("/usr/local/musa-4.3.5/lib/libmusart.so")
    rt.musaDeviceEnablePeerAccess.restype = ctypes.c_int
    rt.musaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
    rc = rt.musaDeviceEnablePeerAccess(1 - local_rank, 0)
    dist.init_process_group(backend="mccl")

    N = 2560
    BLOCK = 256
    NBLK = triton.cdiv(N, BLOCK)
    grid = (NBLK,)

    mine = torch.full((N,), float(rank + 1), dtype=torch.float32, device="musa")
    my_stage = torch.zeros((N,), dtype=torch.float32, device="musa")
    my_flag = torch.zeros((NBLK,), dtype=torch.int32, device="musa")
    out = torch.zeros((N,), dtype=torch.float32, device="musa")

    # 跨进程 peer 访问必须走 IPC handle：两个进程各自的 data_ptr 在 UVA 下可能完全相同，
    # 直接传地址会"写到自己"（本脚本第一版就是这么错的）。
    HANDLE_SZ = 64

    class IpcHandle(ctypes.Structure):
        _fields_ = [("b", ctypes.c_uint8 * HANDLE_SZ)]

    rt.musaIpcGetMemHandle.restype = ctypes.c_int
    rt.musaIpcGetMemHandle.argtypes = [ctypes.POINTER(IpcHandle), ctypes.c_void_p]
    # 注意：MUipcMemHandle 是**按值**传递的 64 字节结构体（不是指针）
    rt.musaIpcOpenMemHandle.restype = ctypes.c_int
    rt.musaIpcOpenMemHandle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), IpcHandle, ctypes.c_uint,
    ]

    def get_handle(t):
        h = IpcHandle()
        r = rt.musaIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(t.data_ptr()))
        assert r == 0, f"musaIpcGetMemHandle rc={r}"
        return bytes(h.b)

    def open_handle(hb):
        h = IpcHandle()
        for i, v in enumerate(hb):
            h.b[i] = v
        out_ptr = ctypes.c_void_p()
        r = rt.musaIpcOpenMemHandle(ctypes.byref(out_ptr), h, 1)
        assert r == 0, f"musaIpcOpenMemHandle rc={r}"
        return int(out_ptr.value)

    # 交换：每边把自己的 stage / flag 句柄发给对端
    my_h = torch.frombuffer(bytearray(get_handle(my_stage)), dtype=torch.uint8).to("musa")
    my_fh = torch.frombuffer(bytearray(get_handle(my_flag)), dtype=torch.uint8).to("musa")
    peer_h = torch.zeros(HANDLE_SZ, dtype=torch.uint8, device="musa")
    peer_fh = torch.zeros(HANDLE_SZ, dtype=torch.uint8, device="musa")
    peer = 1 - rank
    if rank == 0:
        dist.send(my_h, dst=1); dist.send(my_fh, dst=1)
        dist.recv(peer_h, src=1); dist.recv(peer_fh, src=1)
    else:
        dist.recv(peer_h, src=0); dist.recv(peer_fh, src=0)
        dist.send(my_h, dst=0); dist.send(my_fh, dst=0)
    peer_stage_ptr = open_handle(bytes(peer_h.cpu().tolist()))
    peer_flag_ptr = open_handle(bytes(peer_fh.cpu().tolist()))
    if rank == 0:
        print(
            f"peer enable rc={rc} nblk={NBLK} | rank0 stage=0x{my_stage.data_ptr():x} "
            f"peer_stage(mapped)=0x{peer_stage_ptr:x}",
            flush=True,
        )

    def run(seq):
        _ar_kernel[grid](
            mine, my_stage, peer_stage_ptr, my_flag, peer_flag_ptr, out, seq,
            N=N, BLOCK=BLOCK, SPIN_LIMIT=2_000_000,
        )

    for t in range(1, 31):
        dist.barrier()
        run(t)
        torch.musa.synchronize()
    ok = bool((out == 3.0).all().item())

    ts = []
    for t in range(100, 400):
        dist.barrier()
        t0 = time.perf_counter()
        run(t)
        torch.musa.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    if rank == 0:
        print(
            f"correct={ok} out[0]={float(out[0]):.2f} | "
            f"latency min {ts[0]:.1f} p50 {ts[len(ts)//2]:.1f} max {ts[-1]:.1f} µs",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
