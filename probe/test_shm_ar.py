"""共享 pinned 主机内存做 TP=2 all-reduce：延迟测量。"""
import os
import time
from multiprocessing import shared_memory

import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
port_hint = os.environ.get("SHM_TAG", "qfnmx_ar")
torch.musa.set_device(torch.device("musa", rank))
dist.init_process_group("mccl", rank=rank, world_size=2)

N = 2560
BYTES = 2 * N * 2 + 64  # 两份数据 + flag 区
if rank == 0:
    shm = shared_memory.SharedMemory(name=port_hint, create=True, size=BYTES)
else:
    shm = shared_memory.SharedMemory(name=port_hint, create=False, size=BYTES)

buf = torch.frombuffer(shm.buf, dtype=torch.bfloat16, count=2 * N)
flags = torch.frombuffer(shm.buf, dtype=torch.int32, count=16, offset=2 * N * 2)
mine, theirs = buf[0:N], buf[N:2 * N]
if rank == 1:
    mine, theirs = theirs, mine

dev = torch.empty(N, device="musa", dtype=torch.bfloat16)
host_stage = torch.empty(N, dtype=torch.bfloat16, pin_memory=False)  # shm 本身就是 host 内存

dist.barrier()


def ar_shm():
    host_stage.copy_(dev, non_blocking=False)   # D2H
    mine.copy_(host_stage)                       # 写入共享区
    flags[rank + 1] = 1                          # 通知
    while flags[2 - rank] == 0:                  # 等对端
        pass
    flags[2 - rank] = 0
    host_stage.copy_(theirs)                     # 读对端
    dev.add_(host_stage)                         # 本地求和 (H2D + add)
    return dev


# 正确性
dev.zero_()
dev[0] = 1.0
dist.barrier()
ar_shm()
torch.musa.synchronize()
dist.barrier()


def bench(name, fn, n=100):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / n * 1e3
    if rank == 0:
        print(f"  {name:30s} {ms*1e3:8.1f} us/call", flush=True)


bench("MCCL all_reduce", lambda: dist.all_reduce(dev), n=100)
bench("shm-pinned AR", ar_shm, n=100)

if rank == 0:
    print(f"  correctness: dev[0]={float(dev[0]):.3f} (expect 2.0)", flush=True)
dist.barrier()
dist.destroy_process_group()
shm.close()
if rank == 0:
    shm.unlink()
