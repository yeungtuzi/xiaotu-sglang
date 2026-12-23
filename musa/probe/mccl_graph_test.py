"""最小实验：MCCL 的 all_reduce 能否被 MUSA Graph 捕获（不经 SGLang / 不装自定义分配器）。"""
import os, sys
import torch
import torchada  # noqa: F401  (提供 MUSA Graph 的 torch.cuda.graph 补丁)
import torch.distributed as dist

rank = int(os.environ["RANK"])
dist.init_process_group("mccl")
dev = torch.device(f"musa:{rank}")
torch.musa.set_device(dev)

x = torch.ones(1024, device=dev, dtype=torch.bfloat16) * (rank + 1)

# 预热（非捕获路径）
for _ in range(5):
    dist.all_reduce(x)
torch.musa.synchronize()
print(f"[rank{rank}] warmup ok, x[0]={x[0].item()}", flush=True)

g = torch.cuda.CUDAGraph()
try:
    with torch.cuda.graph(g):
        dist.all_reduce(x)
    torch.musa.synchronize()
    print(f"[rank{rank}] CAPTURE OK", flush=True)
    x.zero_()
    g.replay()
    torch.musa.synchronize()
    print(f"[rank{rank}] REPLAY OK, x[0]={x[0].item()} (期望 3.0)", flush=True)
except Exception as e:
    print(f"[rank{rank}] CAPTURE FAIL: {type(e).__name__}: {str(e).splitlines()[0][:150]}", flush=True)
