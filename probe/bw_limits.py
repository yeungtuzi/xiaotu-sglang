#!/usr/bin/env python3
"""Bandwidth ceilings with cache-defeating sizes (host RAM and GPU HBM).

User-provided hardware ceilings (2026-12-01): **VRAM 1.5 TB/s, host RAM 720 GB/s**.
Earlier numbers in this project were wrong in both directions:

* GPU "1,614 / 1,698 GB/s" GEMV readings - impossible, the same 84 MB weights were
  re-read every iteration, so they were served from L2, not HBM;
* host "297 GB/s" - a single-threaded numpy reduction, not the machine's ceiling.

This script measures both ends with buffers far larger than any cache and with a
multi-threaded reader, then flags anything above the stated ceiling.

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/bw_limits.py
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch

HOST_GBS = 720.0
HBM_GBS = 1500.0
BYTES = 4 << 30  # 4 GiB >> any L2/L3


def timed(fn, iters: int = 3) -> float:
    """CPU-side: launch overhead is negligible, plain wall clock is fine."""
    fn()
    best = float("inf")
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def timed_gpu(fn, iters: int = 3) -> float:
    """GPU-side: sync on both sides, otherwise the timer only wraps the launch."""
    fn()
    torch.musa.synchronize()
    best = float("inf")
    for _ in range(iters):
        torch.musa.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.musa.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best


def main() -> int:
    failed = 0

    def check(name, gbs, ceiling):
        nonlocal failed
        ok = gbs <= ceiling * 1.02
        failed += not ok
        print(f"[{'OK ' if ok else 'FAIL'}] {name}: {gbs:7.1f} GB/s (ceiling {ceiling:.0f})")

    # ---- host, multi-threaded (torch threads use all cores) -----------------
    n_f32 = BYTES // 4
    host_arr = np.ones(n_f32, dtype=np.float32)
    host_t = torch.from_numpy(host_arr)
    t = timed(lambda: host_t.sum())
    host_torch = BYTES / t / 1e9
    check("host read (torch, all cores)", host_torch, HOST_GBS)

    # ---- host, single-threaded numpy (what I measured before) --------------
    t = timed(lambda: float(host_arr.sum()), iters=2)
    host_np = BYTES / t / 1e9
    print(f"[note] host read (numpy, 1 thread): {host_np:7.1f} GB/s "
          f"- {host_torch / host_np:.1f}x lower than the multi-threaded read")
    del host_arr, host_t

    # ---- GPU: large reduce ------------------------------------------------
    g = torch.ones(BYTES // 2, dtype=torch.bfloat16, device="musa")
    t = timed_gpu(lambda: g.sum())
    check("GPU HBM read (4 GiB reduce)", BYTES / t / 1e9, HBM_GBS)
    del g

    # ---- GPU: 1 GiB GEMV, cache-defeating --------------------------------
    w = torch.randn(65536, 8192, dtype=torch.bfloat16, device="musa")  # 1 GiB
    x = torch.randn(1, 8192, dtype=torch.bfloat16, device="musa")
    t = timed_gpu(lambda: torch.mm(x, w.t()), iters=5)
    wbytes = w.numel() * 2
    gbs = wbytes / t / 1e9
    check(f"GPU GEMV M=1 over {wbytes / 1e9:.2f} GB weights", gbs, HBM_GBS)

    hbm_meas = wbytes / t / 1e9
    print(
        f"\nratio measured HBM/host: {hbm_meas / host_torch:.2f}x "
        f"({hbm_meas:.0f} vs {host_torch:.0f} GB/s); spec ratio {HBM_GBS / HOST_GBS:.2f}x"
    )
    print("ALL PASS" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
