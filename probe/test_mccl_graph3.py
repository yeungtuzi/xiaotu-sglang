"""MCCL 图捕获（带 barrier 同步）：验证官方文档所述支持。"""
import os

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ["RANK"])
    ws = int(os.environ["WORLD_SIZE"])
    dev = torch.device("musa", rank)
    torch.musa.set_device(dev)
    dist.init_process_group("mccl", rank=rank, world_size=ws)
    y = torch.randn(2560, device=dev, dtype=torch.bfloat16)
    res = {}

    def try_capture(name, fn, warm=5):
        for _ in range(warm):
            fn()
        torch.musa.synchronize()
        dist.barrier()
        try:
            g = torch.musa.MUSAGraph()
            with torch.musa.graph(g):
                fn()
            torch.musa.synchronize()
            dist.barrier()
            g.replay()
            torch.musa.synchronize()
            dist.barrier()
            res[name] = "OK"
        except Exception as e:
            res[name] = "FAIL " + str(e).split("\n")[0][:90]
            dist.barrier()

    try_capture("all_reduce", lambda: dist.all_reduce(y))
    try_capture("all_reduce x2", lambda: (dist.all_reduce(y), dist.all_reduce(y)))
    if rank == 0:
        for k, v in res.items():
            print(f"  {k:16s} {v}", flush=True)
    dist.destroy_process_group()


main()
