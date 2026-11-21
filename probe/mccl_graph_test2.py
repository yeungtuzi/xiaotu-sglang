"""最小实验：张量在捕获外分配，捕获体内只放集合通信（隔离 MCCL 本身）。"""
import os
import torch
import torchada  # noqa: F401
import torch.distributed as dist

rank = int(os.environ["RANK"])
dist.init_process_group("mccl")
torch.musa.set_device(torch.device(f"musa:{rank}"))
dev = torch.device(f"musa:{rank}")

x = torch.ones(1024, device=dev, dtype=torch.bfloat16)
gout = torch.empty(2048, device=dev, dtype=torch.bfloat16)
outs = [torch.empty(1024, device=dev, dtype=torch.bfloat16) for _ in range(2)]

cases = {
    "all_reduce": lambda: dist.all_reduce(x),
    "all_gather_into_tensor": lambda: dist.all_gather_into_tensor(gout, x),
    "all_gather_list": lambda: dist.all_gather(outs, x),
    "broadcast": lambda: dist.broadcast(x, src=0),
    "gather_into_group": lambda: (dist.group.WORLD and None, dist.all_gather_into_tensor(gout, x)),
}

for name, fn in cases.items():
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g):
            fn()
        torch.musa.synchronize()
        g.replay()
        torch.musa.synchronize()
        print(f"[rank{rank}] {name:24s} CAPTURE+REPLAY OK", flush=True)
    except Exception as e:
        print(f"[rank{rank}] {name:24s} FAIL: {str(e).splitlines()[0][:90]}", flush=True)
