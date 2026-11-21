"""验证：MCCL 集合通信是否接受"捕获期从竞技场 bump 出来的张量"。"""
import os, sys
sys.path.insert(0, "/home/mccuseradmin/s5000/arena_alloc")
import torch
import torchada  # noqa: F401
import install_arena_alloc as iaa
import torch.distributed as dist

iaa.install(arena_mb=1024)          # 必须在任何分配之前
rank = int(os.environ["RANK"])
dist.init_process_group("mccl")
torch.musa.set_device(torch.device(f"musa:{rank}"))
dev = torch.device(f"musa:{rank}")

x = torch.ones(1024, device=dev, dtype=torch.bfloat16)
gout = torch.empty(2048, device=dev, dtype=torch.bfloat16)

def body_prealloc():
    dist.all_gather_into_tensor(gout, x)

def body_bump():
    out = torch.empty(2048, device=dev, dtype=torch.bfloat16)   # 捕获期 bump 分配
    dist.all_gather_into_tensor(out, x)
    return out

for name, fn in [("prealloc(捕获外分配)", body_prealloc), ("bump(捕获内分配)", body_bump)]:
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    iaa.set_capture(True)
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g):
            fn()
        torch.musa.synchronize(); iaa.set_capture(False)
        g.replay(); torch.musa.synchronize()
        print(f"[rank{rank}] {name:22s} OK  {iaa.stats()}", flush=True)
    except Exception as e:
        iaa.set_capture(False)
        print(f"[rank{rank}] {name:22s} FAIL: {str(e).splitlines()[0][:80]} {iaa.stats()}", flush=True)
