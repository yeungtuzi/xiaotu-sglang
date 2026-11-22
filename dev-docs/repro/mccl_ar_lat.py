#!/usr/bin/env python3
"""纯 decode 形态的 AR 延迟：连续 96 次 [1,2560] bf16 all-reduce（模拟一层 48 层×2 次），
用事件计时、不插 host 同步，测"每次 AR 摊到的设备时间"。

用法：MUSA_VISIBLE_DEVICES=x,y <env 组合> python -m torch.distributed.run --nproc_per_node=2 mccl_ar_lat.py
"""
import os
import statistics

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ.get("RANK", "0"))
    lr = int(os.environ.get("LOCAL_RANK", "0"))
    torch.musa.set_device(lr)
    dist.init_process_group(backend="mccl")

    n = int(os.environ.get("AR_N", "2560"))
    iters = int(os.environ.get("AR_ITERS", "96"))
    x = torch.ones(n, dtype=torch.bfloat16, device="musa")

    # 预热
    for _ in range(10):
        dist.all_reduce(x)
    torch.musa.synchronize()

    def once():
        for _ in range(iters):
            dist.all_reduce(x)

    reps = []
    for _ in range(5):
        dist.barrier()
        torch.musa.synchronize()
        e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
        e0.record()
        once()
        e1.record()
        torch.musa.synchronize()
        reps.append(e0.elapsed_time(e1) / iters * 1000)  # µs/次

    tag = (
        f"PROTOS={os.environ.get('MCCL_PROTOS','-')} "
        f"NCH={os.environ.get('MCCL_NCHANNELS','-')} "
        f"ALGO={os.environ.get('MCCL_ALGO','-')} "
        f"GRAPH_MIX={os.environ.get('MCCL_GRAPH_MIXING_SUPPORT','-')} "
        f"BUFSZ={os.environ.get('MCCL_BUFFSIZE','-')}"
    )
    if rank == 0:
        print(f"{tag} => AR {n*2/1024:.0f}KB: {statistics.median(reps):.1f} µs/次 "
              f"(min {min(reps):.1f} max {max(reps):.1f})", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
