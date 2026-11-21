"""对比：图外 AR vs 图内 AR 的耗时（2 rank，barrier 同步）。"""
import os
import time

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ["RANK"])
    dist.init_process_group("mccl", rank=rank, world_size=int(os.environ["WORLD_SIZE"]))
    torch.musa.set_device(torch.device("musa", rank))
    y = torch.randn(2560, device="musa", dtype=torch.bfloat16)
    N = 50

    for _ in range(5):
        dist.all_reduce(y)
    torch.musa.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(N):
        dist.all_reduce(y)
    torch.musa.synchronize()
    eager_ms = (time.perf_counter() - t0) / N * 1e3

    dist.barrier()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        dist.all_reduce(y)
    torch.musa.synchronize()
    dist.barrier()
    g.replay()
    torch.musa.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(N):
        g.replay()
    torch.musa.synchronize()
    graph_ms = (time.perf_counter() - t0) / N * 1e3
    if rank == 0:
        print(f"eager AR = {eager_ms:.3f} ms/call ; graph AR = {graph_ms:.3f} ms/replay", flush=True)
    dist.destroy_process_group()


main()
