#!/usr/bin/env python3
"""用 "2 次 broadcast + 本地相加" 实现 TP=2 的 all-reduce，并与 MCCL all_reduce 对比。

依据：broadcast 在 LL128 下是**正确且 224 GB/s**（MTLink 真实带宽），
而 all_reduce / all_gather 在 LL128 下是坏的、在 SIMPLE 下只有 15-21 GB/s。

用法：MCCL_PROTOS=1 MUSA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 mccl_ar_via_broadcast.py
"""
import os
import time

import torch
import torch.distributed as dist


def bench(fn, iters=30, warmup=8):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    ts = []
    for _ in range(iters):
        dist.barrier()
        t0 = time.perf_counter()
        fn()
        torch.musa.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return sorted(ts)[len(ts) // 2]


def main():
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.musa.set_device(local_rank)
    dist.init_process_group(backend="mccl")
    proto = os.environ.get("MCCL_PROTOS", "(default)")

    N = 21 * 1024 * 1024 // 2  # 21 MB bf16（与 prefill 每层 AR 同量级）
    nb = N * 2

    # 每个 rank 用不同的常数，验证归约结果是否为 3.0
    x = torch.full((N,), float(rank + 1), dtype=torch.float32, device="musa")
    mine = x.clone()                      # 自己那份
    peer_buf = torch.empty_like(mine)     # 接对方那份

    def ar_via_broadcast():
        # 1) rank0 的值广播进 mine（rank1 的 mine 被覆盖，但它已备份在 x）
        dist.broadcast(mine, src=0)
        # 2) rank1 把 x 广播进 peer_buf
        peer_buf.copy_(x, non_blocking=True)
        dist.broadcast(peer_buf, src=1)
        torch.musa.synchronize()
        return mine + peer_buf

    # 正确性
    out = ar_via_broadcast()
    torch.musa.synchronize()
    ok = bool((out == 3.0).all().item())

    t_ar = bench(ar_via_broadcast)

    # ⚠️ 必须用 zeros 初始化：若 all_reduce 是 no-op，则结果仍是 0（能检出）
    a = torch.zeros((N,), dtype=torch.float32, device="musa")
    a.fill_(float(rank + 1))
    t_mccl = bench(lambda: dist.all_reduce(a))
    ar_ok = bool((a == 3.0).all().item())
    ar_val = float(a[0])

    # 重复检查稳定性（同一进程内跑 3 次）
    for _ in range(3):
        b = torch.zeros((N,), dtype=torch.float32, device="musa")
        b.fill_(float(rank + 1))
        dist.all_reduce(b)
        torch.musa.synchronize()
        o = ar_via_broadcast()
        torch.musa.synchronize()
        if rank == 0:
            print(
                f"  [repeat] all_reduce[0]={float(b[0]):.1f} (应 3.0) "
                f"broadcast_ar[0]={float(o[0]):.1f} (应 3.0)",
                flush=True,
            )

    # 2 次 broadcast 的有效带宽：搬 2×21 MB
    if rank == 0:
        print(
            f"MCCL_PROTOS={proto}: "
            f"all_reduce {t_mccl:7.3f} ms ({nb*2/1e9/(t_mccl/1e3):5.1f} GB/s) correct={ar_ok} | "
            f"2×broadcast+add {t_ar:7.3f} ms ({nb*2/1e9/(t_ar/1e3):5.1f} GB/s) correct={ok} | "
            f"speedup {t_mccl/t_ar:4.2f}x | all_reduce[0]={ar_val}",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
