"""4 组合实验：MCCL all_reduce 在 (WORLD组 | new_group子组) × (捕获前分配 | 捕获期分配) 下的表现。"""
import os, sys
sys.path.insert(0, "/home/mccuseradmin/s5000/arena_alloc")
import torch
import torchada  # noqa: F401
import install_arena_alloc as iaa
import torch.distributed as dist

iaa.install(arena_mb=1024)                    # 必须在任何分配之前
rank = int(os.environ["RANK"])
dist.init_process_group("mccl")
dev = torch.device(f"musa:{rank}")
torch.musa.set_device(dev)

world = dist.group.WORLD
sub = dist.new_group([0, 1])                  # 子组（与 WORLD 同成员，但是独立 ProcessGroup）

pre = torch.ones(1024, device=dev, dtype=torch.bfloat16)

def run(name, group, alloc_in_capture):
    for _ in range(3):
        dist.all_reduce(pre, group=group)
    torch.musa.synchronize()
    iaa.set_capture(True)
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g):
            if alloc_in_capture:
                buf = torch.ones(1024, device=dev, dtype=torch.bfloat16)  # 捕获期 bump 分配
                dist.all_reduce(buf, group=group)
            else:
                dist.all_reduce(pre, group=group)
        torch.musa.synchronize(); iaa.set_capture(False)
        g.replay(); torch.musa.synchronize()
        print(f"[rank{rank}] {name:34s} OK", flush=True)
    except Exception as e:
        iaa.set_capture(False)
        print(f"[rank{rank}] {name:34s} FAIL: {str(e).splitlines()[0][:70]}", flush=True)

run("WORLD + 捕获前分配", world, False)
run("WORLD + 捕获期分配", world, True)
run("子组 + 捕获前分配", sub, False)
run("子组 + 捕获期分配", sub, True)
