"""验证：装 pluggable allocator 后，MCCL 的 all_gather_into_tensor 在普通（非捕获）路径是否也坏。"""
import os, sys
sys.path.insert(0, "/home/mccuseradmin/s5000/arena_alloc")
import torch
import torchada  # noqa: F401
import install_arena_alloc as iaa
import torch.distributed as dist

iaa.install(arena_mb=512)
rank = int(os.environ["RANK"])
dist.init_process_group("mccl")
dev = torch.device(f"musa:{rank}")
torch.musa.set_device(dev)

x = torch.ones(1024, device=dev, dtype=torch.bfloat16)
out = torch.empty(2048, device=dev, dtype=torch.bfloat16)
try:
    dist.all_gather_into_tensor(out, x)
    torch.musa.synchronize()
    print(f"[rank{rank}] EAGER allgather OK  sum={out.sum().item()}", flush=True)
except Exception as e:
    print(f"[rank{rank}] EAGER allgather FAIL: {str(e).splitlines()[0][:90]}", flush=True)

y = torch.ones(1024, device=dev, dtype=torch.bfloat16)
try:
    dist.all_reduce(y)
    torch.musa.synchronize()
    print(f"[rank{rank}] EAGER all_reduce OK sum={y[0].item()}", flush=True)
except Exception as e:
    print(f"[rank{rank}] EAGER all_reduce FAIL: {str(e).splitlines()[0][:90]}", flush=True)
