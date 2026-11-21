"""测 MCCL all-reduce 单次延迟（2 卡），估算每 token 上百次 AR 的代价。"""
import os
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank: int, world: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    vis = os.environ.get("MUSA_VISIBLE_DEVICES", "0,1").split(",")
    torch.musa.set_device(int(vis[rank]))
    dist.init_process_group("mccl", rank=rank, world_size=world)
    out = []
    for shape in [(1, 2560), (1, 10240), (59, 2560), (4, 2560)]:
        t = torch.randn(*shape, device="musa", dtype=torch.bfloat16)
        for _ in range(10):
            dist.all_reduce(t)
        torch.musa.synchronize()
        n = 100
        t0 = time.time()
        for _ in range(n):
            dist.all_reduce(t)
        torch.musa.synchronize()
        out.append((shape, (time.time() - t0) / n * 1e3))
    if rank == 0:
        for shape, ms in out:
            print(f"[MCCL] all_reduce {shape} = {ms:.3f} ms")
    dist.destroy_process_group()


if __name__ == "__main__":
    world = 2
    mp.spawn(worker, args=(world, 29577), nprocs=world, join=True)
