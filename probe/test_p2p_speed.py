"""P2P 原语延迟：跨卡写 + 本地读，并与 MCCL AR 对比（含图内）。"""
import time

import torch
import torch.distributed as dist

rank = int(__import__("os").environ["RANK"])
torch.musa.set_device(torch.device("musa", rank))
dist.init_process_group("mccl", rank=rank, world_size=2)

N = 2560
local = torch.randn(N, device="musa", dtype=torch.bfloat16)
peer_dev = torch.device("musa", 1 - rank)
peer_buf = torch.zeros(N, device=peer_dev, dtype=torch.bfloat16)   # 对端会写这里
mine_buf = torch.zeros(N, device="musa", dtype=torch.bfloat16)     # 我给对端写的目标
flag_peer = torch.zeros(1, device=peer_dev, dtype=torch.int32)
flag_mine = torch.zeros(1, device="musa", dtype=torch.int32)

dist.barrier()


def bench(name, fn, n=200, sync_each=True):
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
        if sync_each:
            torch.musa.synchronize()
    if not sync_each:
        torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / n * 1e3
    if rank == 0:
        print(f"  {name:34s} {ms*1e3:8.1f} us/call", flush=True)


# 1) MCCL AR（参考）
bench("MCCL all_reduce (sync/call)", lambda: dist.all_reduce(local), n=100)
# 2) 跨卡写（P2P copy，无同步）
bench("P2P write only (no sync)", lambda: peer_buf.copy_(local), n=200, sync_each=False)
# 3) 跨卡写 + 同步
bench("P2P write + sync", lambda: peer_buf.copy_(local), n=100)

dist.destroy_process_group()
