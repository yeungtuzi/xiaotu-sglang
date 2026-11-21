#!/usr/bin/env python3
"""MUSA 双卡链路/集合通信基线：区分"链路慢"还是"MCCL 选错路径"。

1) peer copy（`Tensor.copy_` 跨 device / cudaMemcpyPeer）：链路本身带宽；
2) send/recv：MCCL 点对点；
3) all_reduce：MCCL 集合通信（受 MCCL_PROTOS 影响，见外层脚本对比）。

用法：MUSA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 mccl_p2p_bench.py
"""
import os
import time

import torch
import torch.distributed as dist


def stat(times):
    s = sorted(times)
    return s[0], s[len(s) // 2], s[-1]


def main():
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.musa.set_device(local_rank)
    dist.init_process_group(backend="mccl")
    dev = torch.musa.current_device()
    peer = 1 - local_rank

    N = 20971520  # 与 prefill 每层 all-reduce 同量级（20 MB ≈ 4096×2560 bf16）
    iters = 100

    # 1) peer copy 带宽（两个方向都测）
    src = torch.ones(N // 2, dtype=torch.bfloat16, device=f"musa:{local_rank}")
    if rank == 0:
        dst = torch.empty(N // 2, dtype=torch.bfloat16, device="musa:1")
        for _ in range(10):
            dst.copy_(src, non_blocking=False)
        torch.musa.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            dst.copy_(src, non_blocking=False)
            torch.musa.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        mn, p50, mx = stat(ts)
        gb = (N * 2 / 2) / 1e9
        print(f"[peer copy 0->1] {gb*1e3:7.1f} MB | min {mn:6.3f} p50 {p50:6.3f} max {mx:7.3f} ms "
              f"| BW p50 {gb/(p50/1e3):6.1f} GB/s", flush=True)

    # 2) send/recv（MCCL 点对点）
    t = torch.ones(N // 2, dtype=torch.bfloat16, device="musa")
    dist.barrier()
    if rank == 0:
        for _ in range(10):
            dist.send(t, dst=1)
        torch.musa.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            dist.send(t, dst=1)
            torch.musa.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        mn, p50, mx = stat(ts)
        gb = (N // 2) * 2 / 1e9
        print(f"[mccl send 0->1] {gb*1e3:7.1f} MB | min {mn:6.3f} p50 {p50:6.3f} max {mx:7.3f} ms "
              f"| BW p50 {gb/(p50/1e3):6.1f} GB/s", flush=True)
    else:
        for _ in range(10):
            dist.recv(t, src=0)
        torch.musa.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            dist.recv(t, src=0)
            torch.musa.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        mn, p50, mx = stat(ts)
        gb = (N // 2) * 2 / 1e9
        print(f"[mccl recv 0<-1] {gb*1e3:7.1f} MB | min {mn:6.3f} p50 {p50:6.3f} max {mx:7.3f} ms "
              f"| BW p50 {gb/(p50/1e3):6.1f} GB/s", flush=True)

    # 3) all_reduce（与 prefill 同尺寸）
    a = torch.ones(N // 2, dtype=torch.bfloat16, device="musa")
    for _ in range(10):
        dist.all_reduce(a)
    torch.musa.synchronize()
    ts = []
    for _ in range(iters):
        dist.barrier()
        t0 = time.perf_counter()
        dist.all_reduce(a)
        torch.musa.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    if rank == 0:
        mn, p50, mx = stat(ts)
        gb = (N // 2) * 2 / 1e9
        print(f"[mccl all_reduce] {gb*1e3:7.1f} MB | min {mn:6.3f} p50 {p50:6.3f} max {mx:7.3f} ms "
              f"| BW p50 {gb/(p50/1e3):6.1f} GB/s | max/min {mx/max(mn,1e-6):5.1f}x", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
