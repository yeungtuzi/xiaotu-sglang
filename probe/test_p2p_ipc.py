"""探测 MUSA P2P/IPC 能力并测最小 custom AR。"""
import os

import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
ws = int(os.environ["WORLD_SIZE"])
torch.musa.set_device(torch.device("musa", rank))
dist.init_process_group("mccl", rank=rank, world_size=ws)

info = []
info.append(f"device_count={torch.musa.device_count()}")
try:
    info.append(f"peer_access(0,1)={torch.musa.can_device_access_peer(0, 1)}")
except Exception as e:
    info.append(f"can_device_access_peer missing: {type(e).__name__}")

ipc_apis = [n for n in dir(torch.musa) if "ipc" in n.lower() or "Ipc" in n]
info.append(f"musa ipc apis={ipc_apis}")
cudart = None
try:
    cudart = torch.musa.cudart()
    info.append("cudart available")
except Exception as e:
    info.append(f"cudart missing: {type(e).__name__}")
if rank == 0:
    print("\n".join(info), flush=True)

# 最小 custom AR：P2P 对拷 + 本地相加
N = 2560
x = torch.randn(N, device="musa", dtype=torch.bfloat16)
y = torch.randn(N, device="musa", dtype=torch.bfloat16)  # 对端会写这里
dist.barrier()
dist.all_reduce(x)  # 参考值
torch.musa.synchronize()

# P2P 拷贝：rank r 写入 peer 的 staging 缓冲
try:
    peer = (rank + 1) % ws
    staging = torch.zeros(N, device=f"musa:{peer}", dtype=torch.bfloat16)
    src = torch.randn(N, device="musa", dtype=torch.bfloat16)
    dist.barrier()
    staging.copy_(src)
    torch.musa.synchronize()
    dist.barrier()
    ok = torch.allclose(staging.cpu(), src.cpu())
    if rank == 0:
        print(f"P2P cross-device copy result ok={ok}", flush=True)
except Exception as e:
    if rank == 0:
        print(f"P2P copy FAILED: {type(e).__name__}: {str(e)[:110]}", flush=True)

dist.destroy_process_group()
