"""测量两卡 all-reduce 实际带宽（判断 MCCL/PCIe 是否被其他 GPU 负载拖累）。

用法（容器内，两张空闲卡）：
  MUSA_VISIBLE_DEVICES=2,3 python3.10 probe_ar_bw.py [MB]
"""
import os, sys, time
import torch
import torch.distributed as dist

MB = int(sys.argv[1]) if len(sys.argv) > 1 else 256
dist.init_process_group(backend="mccl")
rank = dist.get_rank()
world = dist.get_world_size()
dev = torch.device(f"musa:{rank}")
torch.musa.set_device(dev)

n = MB * 1024 * 1024 // 4
x = torch.randn(n, dtype=torch.float32, device=dev)

for _ in range(3):
    dist.all_reduce(x)

torch.musa.synchronize()
t0 = time.perf_counter()
iters = 20
for _ in range(iters):
    dist.all_reduce(x)
torch.musa.synchronize()
dt = (time.perf_counter() - t0) / iters

# ring all-reduce 的"总线带宽"惯例：2*(N-1)/N * bytes / t
busy = 2 * (world - 1) / world * n * 4 / dt / 1e9
algo = n * 4 / dt / 1e9
if rank == 0:
    print(f"world={world} size={MB}MiB all_reduce_time={dt*1000:.2f}ms "
          f"algo={algo:.1f}GB/s busbw={busy:.1f}GB/s", flush=True)
dist.destroy_process_group()
