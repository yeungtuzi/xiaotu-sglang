"""图内 per-kernel 开销：捕获 N 个极小 Triton kernel，测 replay 时间。"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _tiny(X):
    pid = tl.program_id(0)
    v = tl.load(X + pid)
    tl.store(X + pid, v + 1.0)


x = torch.zeros(64, device="musa")
NS = [64, 256, 1024, 4096]
for n in NS:
    for _ in range(3):
        for i in range(min(n, 64)):
            _tiny[(1,)](x)
    torch.musa.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g, capture_error_mode="relaxed"):
        for i in range(n):
            _tiny[(1,)](x)
    torch.musa.synchronize()
    g.replay()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    R = 5
    for _ in range(R):
        g.replay()
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / R * 1e3
    print(f"n_kernels={n:5d} replay={ms:7.2f}ms  per_kernel={ms/n*1e3:6.2f}us", flush=True)
