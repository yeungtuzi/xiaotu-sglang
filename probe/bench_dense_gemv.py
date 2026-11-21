"""M=1 稠密 bf16 GEMV：库 GEMM vs 自写 split-K GEMV。"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _gemv_splitk(W, X, OUT, N: tl.constexpr, K: tl.constexpr,
                 BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    n = pid_n * BN + tl.arange(0, BN)
    per: tl.constexpr = (K + SPLIT * BK - 1) // (SPLIT * BK)
    acc = tl.zeros((BN, BK), tl.float32)
    for ci in range(pid_k * per, tl.minimum(pid_k * per + per, K // BK)):
        k0 = ci * BK
        w = tl.load(W + n[:, None] * K + k0 + tl.arange(0, BK)[None, :]).to(tl.float32)
        x = tl.load(X + k0 + tl.arange(0, BK)).to(tl.float32)
        acc += w * x[None, :]
    tl.atomic_add(OUT + n, tl.sum(acc, 1))


dev = "musa"
N = K = 2560
W = (torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16)
X = (torch.randn(K, device=dev) * 0.1).to(torch.bfloat16)

ref = (W.float() @ X.float())
best = None
for bn, bk, sp in [(16, 64, 40), (32, 64, 20), (16, 32, 80), (8, 64, 40), (16, 128, 20)]:
    out = torch.zeros(N, device=dev, dtype=torch.float32)
    grid = (N // bn, sp)
    try:
        _gemv_splitk[grid](W, X, out, N, K, bn, bk, sp)
        torch.musa.synchronize()
    except Exception as ex:
        print(f"  {bn},{bk},{sp}: FAIL {str(ex)[:70]}", flush=True)
        continue
    rel = float((out - ref).abs().max() / ref.abs().max())
    for _ in range(2):
        _gemv_splitk[grid](W, X, out, N, K, bn, bk, sp)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    R = 30
    for _ in range(R):
        _gemv_splitk[grid](W, X, out, N, K, bn, bk, sp)
    torch.musa.synchronize()
    us = (time.perf_counter() - t0) / R * 1e6
    gb = N * K * 2 / 1e9
    print(f"  BN={bn:3d} BK={bk:3d} split={sp:2d}: {us:7.1f} us  {gb/us*1e6:6.0f} GB/s  rel={rel:.1e}", flush=True)

# 库 GEMM 对照（M=1）
for _ in range(3):
    y = torch.nn.functional.linear(X[None, :], W)
torch.musa.synchronize()
t0 = time.perf_counter()
R = 30
for _ in range(R):
    y = torch.nn.functional.linear(X[None, :], W)
torch.musa.synchronize()
us = (time.perf_counter() - t0) / R * 1e6
print(f"  library linear: {us:7.1f} us  {N*K*2/1e9/us*1e6:6.0f} GB/s", flush=True)
