#!/usr/bin/env python3
"""MCCL **非归约**集合通信（broadcast / all_gather）的速度与正确性。

目的：LL128 系列协议的缺陷是否只在 **reduce**？如果 broadcast/all_gather 又对又快，
就可以用 "all_gather + 本地相加" 绕过坏掉的 all_reduce，拿到 MTLink 的真实带宽。

用法：MCCL_PROTOS=1 MUSA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 mccl_nonreduce.py
"""
import os
import time

import torch
import torch.distributed as dist


def bench(fn, nbytes, iters=30, warmup=8):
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
    ms = sorted(ts)[len(ts) // 2]
    return ms, (nbytes / 1e9) / (ms / 1e3)


def main():
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.musa.set_device(local_rank)
    dist.init_process_group(backend="mccl")
    proto = os.environ.get("MCCL_PROTOS", "(default)")

    N = 21 * 1024 * 1024 // 2  # 21 MB bf16

    # ---- broadcast 正确性：rank0 用自己的值，rank1 用别的值，广播后必须一致 ----
    mine = torch.full((1024,), float(rank + 1), dtype=torch.float32, device="musa")
    dist.broadcast(mine, src=0)
    torch.musa.synchronize()
    ok_b = bool((mine == 1.0).all().item())

    # ---- all_gather 正确性 ----
    g = torch.empty(2 * 1024, dtype=torch.float32, device="musa")
    dist.all_gather(list(g.view(2, 1024)), torch.full((1024,), float(rank + 1), dtype=torch.float32, device="musa"))
    torch.musa.synchronize()
    ok_g = bool((g.view(2, 1024)[0] == 1.0).all().item() and (g.view(2, 1024)[1] == 2.0).all().item())

    t = torch.ones(N, dtype=torch.bfloat16, device="musa")
    nb = N * 2

    ms, bw = bench(lambda: dist.broadcast(t, src=0), nb)
    if rank == 0:
        print(f"broadcast  {nb/1e6:6.1f} MB: {ms:7.3f} ms  {bw:6.1f} GB/s  correct={ok_b}", flush=True)

    out = torch.empty(2 * N, dtype=torch.bfloat16, device="musa")
    parts = list(out.view(2, N))
    ms, bw = bench(lambda: dist.all_gather(parts, t), nb)
    if rank == 0:
        print(f"all_gather {nb/1e6:6.1f} MB: {ms:7.3f} ms  {bw:6.1f} GB/s  correct={ok_g}", flush=True)

    # ---- all_gather + 本地相加（模拟 TP=2 的 all-reduce）----
    def ar_via_gather():
        dist.all_gather(parts, t)
        torch.musa.synchronize()
        r = parts[0] + parts[1]

    ms, bw = bench(ar_via_gather, nb)
    if rank == 0:
        print(f"AR via gather+add: {ms:7.3f} ms  {bw:6.1f} GB/s (等效)", flush=True)

    # ---- 对照：同一个 all_reduce ----
    a = torch.ones(N, dtype=torch.bfloat16, device="musa")
    ms, bw = bench(lambda: dist.all_reduce(a), nb)
    if rank == 0:
        print(f"all_reduce (对照): {ms:7.3f} ms  {bw:6.1f} GB/s  value={float(a[0]):.1f} (应为 2.0)", flush=True)
    if rank == 0:
        print(f"MCCL_PROTOS={proto} broadcast_ok={ok_b} all_gather_ok={ok_g}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
