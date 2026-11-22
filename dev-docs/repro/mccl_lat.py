#!/usr/bin/env python3
"""MCCL 小消息 all-reduce 延迟（decode 场景：5 KB / 10 KB），用于扫 MCCL_* 开关。"""
import os

import torch
import torch.distributed as dist

rank = int(os.environ.get("RANK", "0"))
lr = int(os.environ.get("LOCAL_RANK", "0"))
torch.musa.set_device(lr)
dist.init_process_group(backend="mccl", device_id=torch.device(f"musa:{lr}"))
dev = torch.device(f"musa:{lr}")

N, ITERS = 2560, 200   # 2560 bf16 = 5 KB
x = torch.randn(N, dtype=torch.bfloat16, device=dev)
# warmup
for _ in range(20):
    dist.all_reduce(x)
torch.musa.synchronize()

e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
dist.barrier()
e0.record()
for _ in range(ITERS):
    dist.all_reduce(x)
e1.record()
torch.musa.synchronize()
us = e0.elapsed_time(e1) / ITERS * 1000
if rank == 0:
    print(f"RESULT 5KB all_reduce: {us:.1f} us/call  ({5.0 / us * 1000:.1f} MB/s effective)")
dist.destroy_process_group()
