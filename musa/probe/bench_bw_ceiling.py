"""设备端读带宽上限：不同 grid 大小、不同工作集。"""
import time

import torch
import triton
import triton.language as tl

dev = "musa"


@triton.jit
def _read(W, OUT, NELEM, BLOCK: tl.constexpr, NBLK: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros((BLOCK,), tl.float32)
    total = NELEM // (BLOCK * NBLK)
    for i in range(total):
        off = (i * NBLK + pid) * BLOCK + tl.arange(0, BLOCK)
        acc += tl.load(W + off).to(tl.float32)
    tl.store(OUT + pid * BLOCK + tl.arange(0, BLOCK), acc)


def bench(mb, nblk, block=1024):
    n = mb * 1024 * 1024
    W = torch.randint(0, 256, (n,), device=dev, dtype=torch.uint8)
    OUT = torch.zeros(nblk * block, device=dev, dtype=torch.float32)
    fn = lambda: _read[(nblk,)](W, OUT, n, BLOCK=block, NBLK=nblk)
    fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    R = 30
    for _ in range(R):
        fn()
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / R * 1e3
    print(f"  {mb:3d} MB  grid={nblk:4d} : {ms*1e3:7.1f} us  {mb/1024/ms*1e3:6.1f} GB/s", flush=True)


print("device read bandwidth ceiling (uint8 loads)", flush=True)
for mb, nblk in [(8, 40), (8, 160), (8, 640), (64, 640), (256, 1280), (256, 4096)]:
    bench(mb, nblk)
