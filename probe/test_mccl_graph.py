"""2 进程 MCCL：all-reduce 能否被 MUSAGraph 捕获 + 图内 Triton kernel。"""
import os

import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _add1(X, N):
    pid = tl.program_id(0)
    offs = pid * 1024 + tl.arange(0, 1024)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    tl.store(X + offs, x + 1.0, mask=mask)


def main():
    rank = int(os.environ["RANK"])
    ws = int(os.environ["WORLD_SIZE"])
    dev = torch.device("musa", rank)
    torch.musa.set_device(dev)
    dist.init_process_group("mccl", rank=rank, world_size=ws)
    x = torch.ones(4096, device=dev)
    y = torch.randn(1024, 1024, device=dev, dtype=torch.bfloat16)
    w = torch.randn(1024, 1024, device=dev, dtype=torch.bfloat16)

    results = {}

    def try_capture(name, fn, warm=3):
        for _ in range(warm):
            fn()
        torch.musa.synchronize()
        try:
            g = torch.musa.MUSAGraph()
            with torch.musa.graph(g):
                fn()
            torch.musa.synchronize()
            g.replay()
            torch.musa.synchronize()
            results[name] = "OK"
        except Exception as e:
            results[name] = "FAIL " + str(e).split("\n")[0][:80]

    try_capture("triton", lambda: _add1[(4,)](x, 4096))
    try_capture("mm", lambda: torch.mm(y, w))
    try_capture("all_reduce", lambda: dist.all_reduce(y))
    try_capture(
        "ar+mm+triton", lambda: (dist.all_reduce(y), torch.mm(y, w), _add1[(4,)](x, 4096))
    )
    if rank == 0:
        for k, v in results.items():
            print(f"  {k:16s} {v}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
