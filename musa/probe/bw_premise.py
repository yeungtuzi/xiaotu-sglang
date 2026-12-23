#!/usr/bin/env python3
"""Is the hot-expert premise true: is GPU memory bandwidth >> host bandwidth?

The whole hot-expert plan assumes the card's memory system is much faster than
the host's, so moving an expert's weights from host DDR into GPU HBM makes
processing it cheaper. This script measures the two ceilings on *this* machine
with the same access pattern (streaming read of a large buffer), then converts
them into the only number that matters for the plan: microseconds per expert.

Measured ceilings:
  * host: multi-threaded streaming read (all cores, numpy chunks)
  * GPU : streaming read + reduce of a large HBM buffer, and a 1-token GEMV

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/bw_premise.py
"""

from __future__ import annotations

import concurrent.futures as cf
import gc
import os
import sys
import time

import numpy as np
import torch

H, I, E = 5120, 2304, 384
MB_PACKED = (2 * I * H / 2 + H * I / 2) / 1e6  # MXFP4 packed, what host holds
MB_FP8 = (2 * I * H + H * I) / 1e6  # FP8 unpacked, what the GPU pool holds


def host_read_gbs(total_mb: int = 4096, threads: int = 64, iters: int = 5) -> float:
    """Aggregate streaming-read bandwidth with `threads` workers."""
    chunk = max(1, total_mb * 1024 * 1024 // threads // 4)
    bufs = [np.ones(chunk, dtype=np.float32) for _ in range(threads)]
    for b in bufs:
        b.sum()

    def work(b):
        return float(b.sum())

    best = float("inf")
    with cf.ThreadPoolExecutor(max_workers=threads) as ex:
        for _ in range(iters):
            t0 = time.perf_counter()
            list(ex.map(work, bufs))
            best = min(best, time.perf_counter() - t0)
    del bufs
    gc.collect()
    return (chunk * 4 * threads) / 1e9 / best  # GB/s


def gpu_read_gbs(mb: int = 2048, iters: int = 20) -> float:
    n = mb * 1024 * 1024 // 4
    a = torch.ones(n, dtype=torch.float32, device="musa")
    a.sum().item()
    best = float("inf")
    for _ in range(iters):
        torch.musa.synchronize()
        t0 = time.perf_counter()
        a.sum().item()
        best = min(best, time.perf_counter() - t0)
    del a
    torch.musa.empty_cache()
    return (n * 4) / 1e9 / best


def gpu_gemv_us(mb: int) -> float:
    """One 1-token FP8-ish GEMV: read `mb` of weights, write one row."""
    rows = int(mb * 1e6 // (H * 1))  # uint8 weights, H per row
    w = torch.ones((rows, H), dtype=torch.uint8, device="musa")
    x = torch.ones(H, dtype=torch.bfloat16, device="musa")
    wf = w.view(torch.float8_e4m3fn).to(torch.bfloat16)
    y = wf @ x
    torch.musa.synchronize()
    best = float("inf")
    for _ in range(20):
        torch.musa.synchronize()
        t0 = time.perf_counter()
        y = wf @ x
        torch.musa.synchronize()
        best = min(best, time.perf_counter() - t0)
    del w, wf, x, y
    torch.musa.empty_cache()
    return best * 1e6


def main() -> int:
    host = host_read_gbs()
    gpu = gpu_read_gbs()
    print(f"host DRAM streaming read (64 threads): {host:.0f} GB/s")
    print(f"GPU HBM streaming read (reduce):       {gpu:.0f} GB/s")
    print(f"ratio GPU/host: {gpu / host:.2f}x\n")

    print(f"per-expert bytes: host holds {MB_PACKED:.1f} MB (mxfp4), GPU pool holds {MB_FP8:.1f} MB (fp8)")
    t_host = MB_PACKED / host * 1e3  # us (MB / (GB/s) * 1e3)
    t_gpu_fp8 = MB_FP8 / gpu * 1e3
    t_gpu_mxfp4 = MB_PACKED / gpu * 1e3  # if the GPU read packed weights directly
    print(f"  theoretical: host {t_host:.1f} us | GPU fp8 {t_gpu_fp8:.1f} us | GPU mxfp4-native {t_gpu_mxfp4:.1f} us")
    gemv_us = gpu_gemv_us(200)
    print(f"  measured GPU 1-token GEMV over 200 MB of weights: {gemv_us:.1f} us "
          f"=> {200 / gemv_us * 1e3:.0f} GB/s")

    verdict = (
        gpu > host * 1.5
        and t_gpu_mxfp4 < t_host
    )
    print(
        f"\npremise (GPU memory system much faster than host): "
        f"{'CONFIRMED' if verdict else 'NOT CONFIRMED'} "
        f"(GPU {gpu:.0f} vs host {host:.0f} GB/s = {gpu/host:.1f}x; "
        f"mxfp4-native GPU {t_gpu_mxfp4:.1f} us vs host {t_host:.1f} us per expert)"
    )
    print("ALL PASS" if verdict else "1 FAILED")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
