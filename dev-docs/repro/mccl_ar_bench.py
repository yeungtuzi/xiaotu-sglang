#!/usr/bin/env python3
"""MCCL all-reduce 微基准：**稳定性**与带宽（怀疑点：几十 ms 的抖动 + 没走 P2P）。

用法（容器内，GPU1/2）：
  MUSA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 mccl_ar_bench.py

输出每个尺寸的 min / p50 / p90 / p99 / max 与对应带宽，并打印 P2P 能力探测。
"""
import argparse
import os
import statistics
import time

import torch
import torch.distributed as dist


def pct(xs, q):
    s = sorted(xs)
    if not s:
        return float("nan")
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--sizes", type=str, default="262144,1310720,5242880,20971520")
    a = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.musa.set_device(local_rank)
    dist.init_process_group(backend="mccl")
    dev = torch.musa.current_device()

    info = []
    if rank == 0:
        try:
            peer = torch.musa.can_device_access_peer(0, 1)
            info.append(f"can_device_access_peer(0,1)={peer}")
        except Exception as e:
            info.append(f"can_device_access_peer 不可用: {type(e).__name__}: {e}")
        info.append(f"world={dist.get_world_size()} backend={dist.get_backend()}")
        print(" | ".join(info), flush=True)

    for n_elems in [int(x) for x in a.sizes.split(",")]:
        t = torch.ones(n_elems, dtype=torch.bfloat16, device="musa")
        for _ in range(a.warmup):
            dist.all_reduce(t)
        torch.musa.synchronize()
        # 逐个计时（每次单独同步），这样才能看到**抖动**而不是平均值
        times = []
        for _ in range(a.iters):
            dist.barrier()
            t0 = time.perf_counter()
            dist.all_reduce(t)
            torch.musa.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
        nbytes = n_elems * 2
        # 环形 AR 的有效带宽：2*(N-1)/N * bytes ≈ bytes（N=2 时等于 1×bytes）
        bw = lambda ms: (nbytes / 1e9) / (ms / 1e3)
        if rank == 0:
            mn, p50, p90, p99, mx = (
                min(times), pct(times, 0.5), pct(times, 0.9), pct(times, 0.99), max(times),
            )
            print(
                f"{nbytes/1e6:8.1f} MB | min {mn:7.3f} p50 {p50:7.3f} p90 {p90:7.3f} "
                f"p99 {p99:7.3f} max {mx:8.3f} ms | BW@min {bw(mn):6.1f} BW@p50 {bw(p50):6.1f} GB/s"
                f" | max/min={mx/max(mn,1e-6):6.1f}x",
                flush=True,
            )
        dist.barrier()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
