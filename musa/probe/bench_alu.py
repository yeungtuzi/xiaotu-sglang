"""设备纯 ALU 吞吐：fp32/bf16 FMA + int32 位运算。"""
import time

import torch
import triton
import triton.language as tl

dev = "musa"


@triton.jit
def _fma_f32(OUT, ITER: tl.constexpr, BLK: tl.constexpr):
    a = tl.full((BLK,), 1.000001, tl.float32)
    b = tl.full((BLK,), 0.999999, tl.float32)
    x = tl.arange(0, BLK).to(tl.float32) * 1e-6
    y = tl.arange(0, BLK).to(tl.float32) * 2e-6
    for _ in range(ITER):
        x = x * a + b
        y = y * b + a
        x = x * a - b
        y = y * b - a
    tl.store(OUT + tl.program_id(0) * BLK + tl.arange(0, BLK), x + y)


@triton.jit
def _int_ops(OUT, ITER: tl.constexpr, BLK: tl.constexpr):
    x = tl.arange(0, BLK).to(tl.int32)
    y = x + 1
    for _ in range(ITER):
        x = (x & 0x7) + ((y >> 3) & 0x5) + ((x ^ y) & 0xFF)
        y = (y >> 1) + ((x >> 2) & 0x3) + (x | y)
    tl.store(OUT + tl.program_id(0) * BLK, tl.sum(x + y))


def bench(kern, name, nblocks=1024, blk=256, iters=2048, vops=4):
    out = torch.zeros(nblocks * blk, device=dev, dtype=torch.float32)
    fn = lambda: kern[(nblocks,)](out, ITER=iters, BLK=blk)
    fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    R = 5
    for _ in range(R):
        fn()
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / R * 1e3
    ops = nblocks * blk * iters * vops * 2  # 每向量元素每 iter 约 vops 次运算
    print(f"  {name:12s} blocks={nblocks:5d} blk={blk} iters={iters}: {ms:7.2f} ms => {ops/ms/1e9:7.2f} Tops/s", flush=True)


print("pure ALU throughput", flush=True)
bench(_fma_f32, "fma_f32")
bench(_int_ops, "int32", vops=6)
bench(_fma_f32, "fma_f32 big", nblocks=4096, iters=4096)
