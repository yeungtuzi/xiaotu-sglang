"""P2P 写/读延迟（分阶段打印，便于定位卡点）。"""
import os
import time

import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
torch.musa.set_device(torch.device("musa", rank))
dist.init_process_group("mccl", rank=rank, world_size=2)
print(f"[r{rank}] pg ready", flush=True)

N = 2560
local = torch.randn(N, device="musa", dtype=torch.bfloat16)
peer = 1 - rank
peer_buf = torch.zeros(N, device=f"musa:{peer}", dtype=torch.bfloat16)
print(f"[r{rank}] bufs ready (peer dev musa:{peer})", flush=True)
dist.barrier()
print(f"[r{rank}] barrier1 done", flush=True)

# 写入对端
t0 = time.perf_counter()
for _ in range(100):
    peer_buf.copy_(local)
torch.musa.synchronize()
dt_write = (time.perf_counter() - t0) / 100 * 1e6
dist.barrier()

# 从对端读回（对端已写入它的值）
mine2 = torch.empty(N, device=f"musa:{peer}", dtype=torch.bfloat16)
t0 = time.perf_counter()
for _ in range(100):
    mine2.copy_(peer_buf)
torch.musa.synchronize()
dt_read = (time.perf_counter() - t0) / 100 * 1e6
dist.barrier()

# MCCL 参考
t0 = time.perf_counter()
for _ in range(100):
    dist.all_reduce(local)
torch.musa.synchronize()
dt_ar = (time.perf_counter() - t0) / 100 * 1e6

if rank == 0:
    print(f"RESULT p2p_write={dt_write:.1f}us p2p_read={dt_read:.1f}us mccl_ar={dt_ar:.1f}us", flush=True)
dist.barrier()
dist.destroy_process_group()
