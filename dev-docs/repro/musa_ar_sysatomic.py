#!/usr/bin/env python3
"""关键重试：把跨设备原子操作改成 **system scope**（`scope="sys"`）+ `.cv` 读缓存修饰。

依据（本轮实测，`musa_p2p_attrs.py`）：
    NATIVE_ATOMIC_SUPPORTED = 1
    ATOMIC_SUPPORTED        = 1
    MTLINK_PORT_COUNT       = 2
即 **P2P 原生原子是支持的** ⇒ 之前自定义 AR 里"原子写静默无效"很可能是 Triton
默认 `scope="gpu"` 只对本 device 生效，而不是硬件不支持。

协议：每块 b 独立
  1) 把本 rank 的第 b 块写进 IPC 映射过来的**对端** stage；
  2) `tl.atomic_xchg(peer_flag + b, seq, sem="release", scope="sys")` 置位；
  3) 自旋 `tl.atomic_add(my_flag + b, 0, sem="acquire", scope="sys")` 等对端；
  4) 读自己 stage 的该块（`.cv` 绕过 L1）+ 本 rank 贡献 => 输出。

用法：MUSA_VISIBLE_DEVICES=1,2 PYTHONPATH=... python -m torch.distributed.run \
        --nproc_per_node=2 musa_ar_sysatomic.py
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
    tl.store(peer_stage + offs, v, mask=mask)                     # 1) 写对端
    tl.debug_barrier()
    tl.atomic_xchg(peer_flag + pid, seq, sem="release", scope="sys")   # 2) sys 域置位

    got = tl.atomic_add(my_flag + pid, 0, sem="acquire", scope="sys")  # 3) 自旋
    i = 0
    while (got != seq) and (i < SPIN):
        got = tl.atomic_add(my_flag + pid, 0, sem="acquire", scope="sys")
        i += 1
    tl.debug_barrier()
    pv = tl.load(my_stage + offs, mask=mask, volatile=True, cache_modifier=".cv")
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

    def oh(hb, flags=1):
        h = H()
        for i, v in enumerate(hb):
            h.b[i] = v
        p = ctypes.c_void_p()
        rc = rt.musaIpcOpenMemHandle(ctypes.byref(p), h, flags)
        assert rc == 0, f"open rc={rc}"
        return int(p.value)

    g = torch.Generator(device="cpu")
    g.manual_seed(11)
    base = torch.randn(N, generator=g).to(torch.bfloat16).to("musa")
    mine = (base.float() * (rank + 1)).contiguous()
    ref = mine.clone()
    dist.all_reduce(ref)

    my_stage = torch.zeros(N, dtype=torch.float32, device="musa")
    my_flag = torch.zeros(NBLK, dtype=torch.int32, device="musa")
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
    if rank == 0:
        print(f"ids ok nblk={NBLK} peer_stage=0x{peer_stage:x}", flush=True)

    def run(seq):
        _ar[(NBLK,)](mine, my_stage, peer_stage, my_flag, peer_flag, out, seq,
                     N=N, BLOCK=BLOCK, SPIN=2_000_000)

    bad = 0
    ts = []
    for t in range(1, 201):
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
        print(f"mismatch={bad}/200  latency min {ts[0]:.1f} p50 {ts[100]:.1f} "
              f"p90 {ts[180]:.1f} max {ts[-1]:.1f} µs（含 dist.barrier）", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
