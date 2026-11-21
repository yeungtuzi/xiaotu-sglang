"""MUSA: 同一批小消息 allreduce 在 eager 与图内 replay 的耗时对比（定位 6ms 假象）。"""
import os

import torch
import torchada  # noqa: F401
import torch.distributed as dist
import torch.multiprocessing as mp

N = 98          # 每步的 allreduce 次数（与 profile 一致）
BYTES = 5120    # hidden 2560 bf16


def worker(rank: int, world: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29591"
    torch.musa.set_device(torch.device(f"musa:{rank}"))
    dist.init_process_group("mccl", rank=rank, world_size=world)
    dev = torch.device(f"musa:{rank}")

    x = torch.ones(BYTES // 2, device=dev, dtype=torch.bfloat16)
    for _ in range(5):
        dist.all_reduce(x)
    torch.musa.synchronize()

    def timed(fn, iters=20):
        fn()
        torch.musa.synchronize()
        e0 = torch.musa.Event(enable_timing=True)
        e1 = torch.musa.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.musa.synchronize()
        return e0.elapsed_time(e1) / iters

    def eager_batch():
        for _ in range(N):
            dist.all_reduce(x)

    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        for _ in range(N):
            dist.all_reduce(x)
    torch.musa.synchronize()

    def replay_batch():
        g.replay()

    t_eager = timed(eager_batch, iters=5)      # 每个 iter = 98 次 allreduce
    t_graph = timed(replay_batch, iters=20)    # 每个 iter = 98 次（图内）
    if rank == 0:
        print(f"eager : {t_eager:8.2f} ms / 98 allreduce = {t_eager/N*1000:7.1f} us each", flush=True)
        print(f"graph : {t_graph:8.2f} ms / 98 allreduce = {t_graph/N*1000:7.1f} us each", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    mp.spawn(worker, args=(2,), nprocs=2, join=True)
    print("MCCL_TIMING_DONE", flush=True)
