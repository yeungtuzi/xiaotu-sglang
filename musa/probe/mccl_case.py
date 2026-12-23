"""单个组合：CASE=world_pre|world_alloc|sub_pre|sub_alloc，独立进程，避免 sticky error 互相污染。"""
import os, sys
sys.path.insert(0, "/home/mccuseradmin/s5000/arena_alloc")
import torch
import torchada  # noqa: F401
import install_arena_alloc as iaa
import torch.distributed as dist

case = os.environ["CASE"]
iaa.install(arena_mb=1024)                       # 必须在任何分配之前
rank = int(os.environ["RANK"])
dist.init_process_group("mccl")
dev = torch.device(f"musa:{rank}")
torch.musa.set_device(dev)

group = dist.group.WORLD
if case.startswith("sub"):
    group = dist.new_group([0, 1])

pre = torch.ones(1024, device=dev, dtype=torch.bfloat16)
in_capture = case.endswith("alloc")

for _ in range(3):
    dist.all_reduce(pre, group=group)
torch.musa.synchronize()

iaa.set_capture(True)
g = torch.cuda.CUDAGraph()
try:
    with torch.cuda.graph(g):
        if in_capture:
            buf = torch.ones(1024, device=dev, dtype=torch.bfloat16)
            dist.all_reduce(buf, group=group)
        else:
            dist.all_reduce(pre, group=group)
    torch.musa.synchronize(); iaa.set_capture(False)
    g.replay(); torch.musa.synchronize()
    print(f"[rank{rank}] {case:12s} OK", flush=True)
except Exception as e:
    iaa.set_capture(False)
    print(f"[rank{rank}] {case:12s} FAIL: {str(e).splitlines()[0][:70]}", flush=True)
# 直接退出：MCCL 的析构在有错误时会挂住，挂住的进程会占着 GPU 毒化后续实验
sys.stdout.flush()
os._exit(0)
