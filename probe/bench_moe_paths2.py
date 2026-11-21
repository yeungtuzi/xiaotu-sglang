"""MXFP4 decode GEMV：bf16 反量化 vs LUT 反量化（M=1，真实形状）。"""
import time

import torch
import triton
import triton.language as tl

dev = "musa"
K, N = 2560, 1280
E_ACTIVE, LAYERS = 10, 48


@triton.jit
def _deq_lut(nib):
    nib = nib.to(tl.int32)
    t = tl.zeros(nib.shape, dtype=tl.float32)
    for i in tl.static_range(16):
        if i == 0:
            v = 0.0
        elif i == 1:
            v = 0.5
        elif i == 2:
            v = 1.0
        elif i == 3:
            v = 1.5
        elif i == 4:
            v = 2.0
        elif i == 5:
            v = 3.0
        elif i == 6:
            v = 4.0
        elif i == 7:
            v = 6.0
        elif i == 8:
            v = 0.0
        elif i == 9:
            v = -0.5
        elif i == 10:
            v = -1.0
        elif i == 11:
            v = -1.5
        elif i == 12:
            v = -2.0
        elif i == 13:
            v = -3.0
        elif i == 14:
            v = -4.0
        else:
            v = -6.0
        t = tl.where(nib == i, v, t)
    return t


@triton.jit
def _deq_arith(nib):
    i = nib.to(tl.int32)
    sign = (i >> 3) & 1
    ex = (i >> 1) & 3
    man = i & 1
    val_s = 0.5 * man.to(tl.float32)
    val_n = (2.0 ** ex.to(tl.float32)) * (1.0 + 0.5 * man.to(tl.float32))
    val = tl.where(ex == 0, val_s, val_n)
    return tl.where(sign == 1, -val, val)


@triton.jit
def _gemv(X, W, S, OUT, N_: tl.constexpr, K_: tl.constexpr,
          BN: tl.constexpr, LUT: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), tl.float32)
    for kb in range(0, K_ // 2, 64):
        packed = tl.load(W + offs_n[:, None] * (K_ // 2) + kb + tl.arange(0, 64)[None, :])
        if LUT:
            lo = _deq_lut(packed & 0x0F)
            hi = _deq_lut((packed >> 4) & 0x0F)
        else:
            lo = _deq_arith(packed & 0x0F)
            hi = _deq_arith((packed >> 4) & 0x0F)
        sc = tl.load(S + offs_n * (K_ // 32) + (kb // 16))
        scf = (2.0 ** (sc.to(tl.float32) - 127.0))
        xv = tl.load(X + kb * 2 + tl.arange(0, 64)).to(tl.float32)
        xv2 = tl.load(X + kb * 2 + 64 + tl.arange(0, 64)).to(tl.float32)
        acc += tl.sum(lo * xv[None, :] + hi * xv2[None, :], 1) * scf
    tl.store(OUT + offs_n, acc)


def bench(lut, BN=64):
    X = torch.randn(K, device=dev, dtype=torch.bfloat16)
    W = torch.randint(0, 256, (N, K // 2), device=dev, dtype=torch.uint8)
    S = torch.full((N, K // 32), 127, device=dev, dtype=torch.uint8)
    OUT = torch.empty(N, device=dev, dtype=torch.float32)
    grid = (N // BN,)
    for _ in range(3):
        _gemv[grid](X, W, S, OUT, N, K, BN=BN, LUT=lut)
    torch.musa.synchronize()
    n = E_ACTIVE * LAYERS
    t0 = time.perf_counter()
    for _ in range(n):
        _gemv[grid](X, W, S, OUT, N, K, BN=BN, LUT=lut)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    gb = N * (K // 2) * n / 1e9
    print(f"  lut={int(lut)} BN={BN}: {ms:7.1f}ms / {n} calls => {ms/n*1e3:6.1f}us each, {gb/ms*1e3:5.1f} GB/s", flush=True)


print("emulating one decode step of MoE w1 (10 experts x 48 layers, 1.64MB each = 787MB)", flush=True)
bench(lut=False)
bench(lut=True)
