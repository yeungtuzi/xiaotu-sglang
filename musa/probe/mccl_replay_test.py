"""MUSA: MCCL 集合通信被 CUDA Graph 捕获后 replay 是否能完成（每 rank 看门狗 20s）。"""
import os
import threading

import torch
import torchada  # noqa: F401
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank: int, world: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29577"
    torch.musa.set_device(torch.device(f"musa:{rank}"))
    dist.init_process_group("mccl", rank=rank, world_size=world)
    dev = torch.device(f"musa:{rank}")

    x = torch.ones(1024, device=dev, dtype=torch.float32) * (rank + 1)
    small = torch.zeros(1, device=dev, dtype=torch.float32)
    if rank == 0:
        small.fill_(7.0)

    dist.all_reduce(x)
    torch.musa.synchronize()
    eager = float(x[0].item())
    print(f"[rank{rank}] eager allreduce ok = {eager}", flush=True)

    g = torch.musa.MUSAGraph()
    try:
        with torch.musa.graph(g):
            dist.all_reduce(x)
            dist.broadcast(small, src=0)
    except Exception as e:
        print(f"[rank{rank}] CAPTURE_FAIL {type(e).__name__}: {str(e)[:100]}", flush=True)
        os._exit(3)

    x.zero_()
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
        f"[rank{rank}] REPLAY_OK x0={float(x[0].item())} small={float(small[0].item())}",
        flush=True,
    )


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    mp.spawn(worker, nprocs=2, join=True)
    print("TEST_DONE", flush=True)
