"""down GEMV（N=2560, K=320）配置扫描。"""
import time

import torch

from sglang.kernels.ops.moe.decode_moe_mxfp4 import _gemv

dev = "musa"
E, H, I, T, TOPK = 512, 2560, 320, 1, 10
w2 = torch.randint(0, 256, (E, H, I // 2), device=dev, dtype=torch.uint8)
s2 = torch.full((E, H, I // 32), 127, device=dev, dtype=torch.uint8)
act = torch.randn(T * TOPK, I, device=dev, dtype=torch.float32)
ids = torch.randint(0, E, (T * TOPK,), device=dev, dtype=torch.int32)
y = torch.zeros(T * TOPK, H, device=dev, dtype=torch.float32)

for bn, bkl, sp in [(16, 64, 10), (16, 32, 5), (32, 32, 5), (16, 64, 5), (64, 32, 5), (8, 32, 10)]:
    y.zero_()
    grid = (T * TOPK, (H + bn - 1) // bn, sp)
    args = (w2, s2, act, y, ids, I, H, TOPK, I, bn, bkl, sp,
            w2.stride(0), w2.stride(1), s2.stride(0), s2.stride(1), True)
    try:
        _gemv[grid](*args)
        torch.musa.synchronize()
    except Exception as ex:
        print(f"  BN={bn} BKL={bkl} sp={sp}: FAIL {str(ex)[:60]}", flush=True)
        continue
    for _ in range(3):
        _gemv[grid](*args)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    R = 50
    for _ in range(R):
        _gemv[grid](*args)
    torch.musa.synchronize()
    us = (time.perf_counter() - t0) / R * 1e6
    print(f"  BN={bn:3d} BKL={bkl:3d} split={sp:2d}: {us:7.1f} us", flush=True)
