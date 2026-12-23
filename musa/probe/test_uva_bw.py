"""pinned 主机内存被 GPU 直接读取的带宽（UVA）。"""
import time

import torch
import triton
import triton.language as tl

dev = "musa"


@triton.jit
def _readbw(SRC, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(SRC + offs, mask=mask, other=0.0)
    s = tl.sum(v.to(tl.float32))
    tl.store(OUT + pid, s)


@triton.jit
def _gather_host(SRC, IDX, OUT, D: tl.constexpr, BLOCK: tl.constexpr, NROW):
    row = tl.program_id(0)
    if row < NROW:
        idx = tl.load(IDX + row).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        v = tl.load(SRC + idx * D + offs, mask=mask, other=0.0)
        tl.store(OUT + row * D + offs, v, mask=mask)


N = 64 * 1024 * 1024  # 64M floats = 256 MB
host = torch.randn(N, dtype=torch.float32).pin_memory()
out = torch.zeros(N // 1024 + 1, device=dev, dtype=torch.float32)
for _ in range(2):
    _readbw[(triton.cdiv(N, 1024),)](host, out, N, BLOCK=1024)
torch.musa.synchronize()
t0 = time.perf_counter()
R = 3
for _ in range(R):
    _readbw[(triton.cdiv(N, 1024),)](host, out, N, BLOCK=1024)
torch.musa.synchronize()
ms = (time.perf_counter() - t0) / R * 1e3
print(f"UVA read 256MB from pinned host: {ms:.1f} ms => {N*4/ms*1e3/1e9:.1f} GB/s", flush=True)

# PLE 场景：从 host 表 gather 行
D = 320
TAB = 8 * 1024 * 1024 // 4  # 8MB 表
host_tab = torch.randn(D * 4096, dtype=torch.float32).pin_memory()
idx = torch.randint(0, 4096, (512,), device=dev)
gout = torch.zeros(512, D, device=dev, dtype=torch.float32)
for _ in range(2):
    _gather_host[(512,)](host_tab, idx, gout, D, BLOCK=512, NROW=512)
torch.musa.synchronize()
t0 = time.perf_counter()
R = 20
for _ in range(R):
    _gather_host[(512,)](host_tab, idx, gout, D, BLOCK=512, NROW=512)
torch.musa.synchronize()
us = (time.perf_counter() - t0) / R * 1e6
print(f"host-table gather 512 rows x {D}: {us:.1f} us/call", flush=True)
