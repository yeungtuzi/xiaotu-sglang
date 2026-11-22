#!/usr/bin/env python3
"""显存延迟（指针追逐）：16KB(L1) / 4MB(L2) / 256MB / 1GB(HBM)，并测多线程吞吐。"""
import ctypes
import os

import torch

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libqfnmx_lat.so")
torch.musa.set_device(0)
lib = ctypes.CDLL(LIB)
lib.chase_run.argtypes = [ctypes.c_uint64] * 3 + [ctypes.c_int] * 2
st = torch.musa.current_stream().musa_stream
out = torch.zeros(4096, dtype=torch.int32, device="musa")

ITERS = 2000
for label, n in (("16 KB (L1)", 4096), ("4 MB (L2)", 1 << 20), ("64 MB", 1 << 24),
                 ("256 MB (HBM)", 1 << 26)):
    # 建立随机置换链：next[i] = perm[i]
    perm = torch.randperm(n, dtype=torch.int32)
    nxt = perm.to("musa")
    torch.musa.synchronize()
    # warmup
    lib.chase_run(st, nxt.data_ptr(), out.data_ptr(), 100, 32)
    torch.musa.synchronize()
    for nthr in (1, 32):
        e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
        e0.record()
        for _ in range(5):
            lib.chase_run(st, nxt.data_ptr(), out.data_ptr(), ITERS, nthr)
        e1.record()
        torch.musa.synchronize()
        us = e0.elapsed_time(e1) / 5 * 1000
        per = us / ITERS * 1000
        print(f"{label:12s} threads={nthr:3d}: {us:8.1f} µs / {ITERS} 步 => {per:6.1f} ns/次依赖 load")
