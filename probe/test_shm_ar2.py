"""共享 pinned 内存（shm）做 TP=2 all-reduce：实现 + 延迟测量。"""
import os
import time
from multiprocessing import shared_memory

import numpy as np
import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
TAG = os.environ.get("SHM_TAG", "qfnmx_ar")
torch.musa.set_device(torch.device("musa", rank))
dist.init_process_group("mccl", rank=rank, world_size=2)

N = 2560  # bf16 元素数
NBYTES = N * 2
SIZE = NBYTES * 2 + 64

if rank == 0:
    shm = shared_memory.SharedMemory(name=TAG, create=True, size=SIZE)
    for i in range(SIZE):
        shm.buf[i] = 0
    time.sleep(0.6)
else:
    for _ in range(400):
        try:
            shm = shared_memory.SharedMemory(name=TAG, create=False, size=SIZE)
            break
        except FileNotFoundError:
            time.sleep(0.05)
    else:
        raise RuntimeError("shm not found")

# 两个槽：rank0 用 [0:N]，rank1 用 [N:2N]；flag 区在后 64 字节
slots = torch.frombuffer(shm.buf, dtype=torch.bfloat16, count=2 * N)
flags = np.ndarray((8,), dtype=np.int64, buffer=shm.buf, offset=NBYTES * 2)
mine = slots[rank * N : (rank + 1) * N]
peer = slots[(1 - rank) * N : (2 - rank) * N]

dev_in = torch.randn(N, device="musa", dtype=torch.bfloat16)
dev_out = torch.empty_like(dev_in)
dev_peer = torch.empty_like(dev_in)

dist.barrier()
ref = dev_in.clone()
dist.all_reduce(ref)
torch.musa.synchronize()

seq = [0]


def ar_shm():
    seq[0] += 1
    mine.copy_(dev_in)               # D2H -> 共享内存（behind the scenes 同步）
    flags[rank] = seq[0]
    spin = 0
    while flags[1 - rank] != seq[0]:
        spin += 1
        if spin > 200_000_000:
            raise RuntimeError("spin timeout")
    dev_peer.copy_(peer)             # 从共享内存 H2D
    dev_out.copy_(dev_in).add_(dev_peer)


# 正确性
ar_shm()
torch.musa.synchronize()
dist.barrier()
err = (dev_out.float() - ref.float()).abs().max().item() if rank == 0 else 0.0


def bench(name, fn, n=50):
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / n * 1e3
    if rank == 0:
        print(f"  {name:26s} {ms*1e3:8.1f} us/call", flush=True)


bench("shm AR (D2H+spin+H2D)", ar_shm)
bench("MCCL all_reduce", lambda: dist.all_reduce(dev_in))
if rank == 0:
    print(f"  correctness max_err={err:.5f}", flush=True)
dist.barrier()
dist.destroy_process_group()
shm.close()
if rank == 0:
    shm.unlink()
