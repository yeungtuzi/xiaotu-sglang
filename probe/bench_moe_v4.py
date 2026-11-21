"""MXFP4 decode GEMV v4：位运算→fp16 位型（无 gather/exp2）+ split-K。"""
import time

import torch
import triton
import triton.language as tl

dev = "musa"
K, N = 2560, 1280
EXPERTS, LAYERS = 10, 48


@triton.jit
def _deq_bits(nib):
    """e2m1 -> fp16 数值（位运算构造，无查表无 exp2）。"""
    m = nib & 0x7
    s = (nib >> 3) & 0x1
    # m>=2: exp = 14 + (m>>1), man = (m&1)<<9 ; m==1: 0x3800(0.5) ; m==0: 0
    exp = 14 + (m >> 1)
    bits = (exp << 10) | ((m & 1) << 9)
    v = tl.where(m >= 2, bits, tl.where(m == 1, 0x3800, 0))
    v = v | (s << 15)
    return v.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _gemv(W, S, X, OUT, K_: tl.constexpr, N_: tl.constexpr,
          BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    k0 = pid_k * (K_ // SPLIT)
    acc = tl.zeros((BN,), tl.float32)
    for kk in range(k0, k0 + K_ // SPLIT, BK):
        rows = offs_n[:, None] * (K_ // 2) + (kk // 2) + tl.arange(0, BK // 2)[None, :]
        packed = tl.load(W + rows).to(tl.int32)
        sc = tl.load(S + offs_n * (K_ // 32) + (kk // 32))
        scf = tl.exp2(sc.to(tl.float32) - 127.0)
        xe = tl.load(X + kk + tl.arange(0, BK // 2) * 2).to(tl.float32)
        xo = tl.load(X + kk + 1 + tl.arange(0, BK // 2) * 2).to(tl.float32)
        lo = _deq_bits(packed & 0xF)
        hi = _deq_bits((packed >> 4) & 0xF)
        acc += tl.sum(lo * xe[None, :] + hi * xo[None, :], 1) * scf
    tl.atomic_add(OUT + offs_n, acc)


def bench(BN, BK, SPLIT):
    X = torch.randn(K, device=dev, dtype=torch.bfloat16)
    W = torch.randint(0, 256, (N, K // 2), device=dev, dtype=torch.uint8)
    S = torch.full((N, K // 32), 127, device=dev, dtype=torch.uint8)
    OUT = torch.zeros(N, device=dev, dtype=torch.float32)
    grid = (N // BN, SPLIT)
    fn = lambda: _gemv[grid](W, S, X, OUT, K, N, BN=BN, BK=BK, SPLIT=SPLIT)
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    n = EXPERTS * LAYERS
    t0 = time.perf_counter()
    for _ in range(n):
        OUT.zero_()
        fn()
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    gb = N * (K // 2) * n / 1e9
    print(f"  BN={BN:3d} BK={BK:3d} split={SPLIT:2d}: {ms/n*1e3:7.1f}us  {gb/ms*1e3:6.1f} GB/s", flush=True)


print("expert w = 1.64 MB; 480 expert-matmuls per step; 库内核基准 = 21us/个 (75 GB/s)", flush=True)
for bn, bk, sp in [(32, 256, 8), (32, 512, 8), (64, 256, 8), (32, 256, 16), (64, 512, 16), (32, 128, 4)]:
    bench(bn, bk, sp)
