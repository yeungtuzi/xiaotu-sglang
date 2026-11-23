#!/usr/bin/env python3
"""MCCL all-reduce 的 延迟-带宽曲线（判断走 MTLink 还是 PCIe）。

若大消息带宽只有 ~20-25 GB/s ⇒ PCIe 级别；若 100+ GB/s ⇒ MTLink。
"""
import os

import torch
import torch.distributed as dist

rank = int(os.environ.get("RANK", "0"))
lr = int(os.environ.get("LOCAL_RANK", "0"))
torch.musa.set_device(lr)
dist.init_process_group(backend="mccl", device_id=torch.device(f"musa:{lr}"))
dev = torch.device(f"musa:{lr}")

SIZES = [2560, 32768, 262144, 2097152, 8388608]  # bf16 元素数：5KB .. 16MB
ITERS = {2560: 300, 32768: 200, 262144: 100, 2097152: 40, 8388608: 20}

rows = []
for n in SIZES:
    x = torch.randn(n, dtype=torch.bfloat16, device=dev)
    for _ in range(20):
        dist.all_reduce(x)
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    dist.barrier()
    e0.record()
    it = ITERS[n]
    for _ in range(it):
        dist.all_reduce(x)
    e1.record()
    torch.musa.synchronize()
    us = e0.elapsed_time(e1) / it * 1000
    nbytes = n * 2
    gbs = nbytes / us / 1000.0
    rows.append((nbytes, us, gbs))
    del x

if rank == 0:
    print(f"{'bytes':>12s} {'us/call':>10s} {'GB/s':>10s}")
    for nb, us, gbs in rows:
        print(f"{nb:12d} {us:10.1f} {gbs:10.2f}")
dist.destroy_process_group()
