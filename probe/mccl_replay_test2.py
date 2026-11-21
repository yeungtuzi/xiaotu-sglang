"""区分：图 replay 是否正常工作 vs MCCL 集合通信是否被吞掉。"""
import os
import threading

import torch
import torchada  # noqa: F401
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank: int, world: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29578"
    torch.musa.set_device(torch.device(f"musa:{rank}"))
    dist.init_process_group("mccl", rank=rank, world_size=world)
    dev = torch.device(f"musa:{rank}")

    x = torch.ones(1024, device=dev, dtype=torch.float32) * (rank + 1)
    plain = torch.zeros(8, device=dev, dtype=torch.float32)
    small = torch.zeros(1, device=dev, dtype=torch.float32)
    if rank == 0:
        small.fill_(7.0)
    dist.all_reduce(x)
    torch.musa.synchronize()

    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        dist.all_reduce(x)          # 期望 replay 时生效
        dist.broadcast(small, src=0)
        plain.add_(5.0)             # 对照：普通算子

    x.zero_()
    plain.zero_()
    small.zero_()
    if rank == 0:
        small.fill_(7.0)
    torch.musa.synchronize()

    done = threading.Event()

    def replay():
        g.replay()
        torch.musa.synchronize()
        done.set()

    threading.Thread(target=replay, daemon=True).start()
    if not done.wait(20):
        print(f"[rank{rank}] REPLAY_STUCK", flush=True)
        os._exit(9)
    print(
        f"[rank{rank}] plain={float(plain[0].item())} "
        f"allreduce_x0={float(x[0].item())} broadcast_small={float(small[0].item())}",
        flush=True,
    )


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    mp.spawn(worker, args=(2,), nprocs=2, join=True)
    print("TEST_DONE", flush=True)
