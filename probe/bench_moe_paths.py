"""MXFP4 decode GEMV：bf16 反量化路径 vs LUT→FP8 路径（M=1）。"""
import time

import torch
import triton
import triton.language as tl

dev = "musa"
K, N = 2560, 1280          # 单专家 w1: [N, K]，MXFP4 打包
E_ACTIVE, LAYERS = 10, 48  # 每步 10 个活跃专家 × 48 层

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


@triton.jit
def _deq_lut(nib):
    nib = nib.to(tl.int32)
    t = tl.zeros_like(nib).to(tl.float32)
    for i in tl.static_range(16):
        t = tl.where(nib == i, (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                                0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)[i], t)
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
def _gemv_kernel(X, W, S, OUT, N_: tl.constexpr, K_: tl.constexpr,
                 BN: tl.constexpr, FP8: tl.constexpr, LUT: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), tl.float32)
    for kb in range(0, K_ // 2, 64):          # 每次读 64 字节 = 128 个 4-bit 值
        packed = tl.load(W + offs_n[:, None] * (K_ // 2) + kb + tl.arange(0, 64)[None, :])
        lo = _deq_lut(packed & 0x0F) if LUT else _deq_arith(packed & 0x0F)
        hi = _deq_lut((packed >> 4) & 0x0F) if LUT else _deq_arith((packed >> 4) & 0x0F)
        sc = tl.load(S + offs_n * (K_ // 32) + (kb // 16))  # 每 32 个值一个 e8m0
        scf = (2.0 ** (sc.to(tl.int32) - 127)).to(tl.float32)
        xv = tl.load(X + (kb * 2) + tl.arange(0, 64))
        xv2 = tl.load(X + (kb * 2) + 64 + tl.arange(0, 64))
        if FP8:
            a = tl.dot((tl.join(xv, xv2).to(tl.float32) / 1.0).to(tl.float8e4nv).reshape(1, 128),
                       (tl.join(lo, hi).to(tl.float32)).to(tl.float8e4nv).reshape(128, 1),
                       input_precision="ieee")
            acc += tl.sum(a.to(tl.float32), 1).reshape(BN) * 0
        else:
            acc += tl.sum((tl.join(lo, hi) * tl.join(xv, xv2)[None, :].to(tl.float32)), 1) * scf
    tl.store(OUT + offs_n, acc)


def bench(fp8, lut, BN=64, iters=None):
    X = torch.randn(K, device=dev, dtype=torch.bfloat16)
    W = torch.randint(0, 256, (N, K // 2), device=dev, dtype=torch.uint8)
    S = torch.full((N, K // 32), 127, device=dev, dtype=torch.uint8)
    OUT = torch.empty(N, device=dev, dtype=torch.float32)
    grid = (N // BN,)
    for _ in range(3):
        _gemv_kernel[grid](X, W, S, OUT, N, K, BN=BN, FP8=fp8, LUT=lut)
    torch.musa.synchronize()
    n = iters or (E_ACTIVE * LAYERS)
    t0 = time.perf_counter()
    for _ in range(n):
        _gemv_kernel[grid](X, W, S, OUT, N, K, BN=BN, FP8=fp8, LUT=lut)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    bytes_read = N * (K // 2) * n
    print(f"  fp8={int(fp8)} lut={int(lut)} BN={BN}: {ms:7.1f}ms for {n} expert-matmuls "
          f"=> {ms/n*1e3:6.1f}us each, {bytes_read/ms*1e3/1e9:5.1f} GB/s", flush=True)


print("per-step emulation: 10 experts x 48 layers x 1.6MB = ~790MB", flush=True)
bench(fp8=False, lut=False)
bench(fp8=False, lut=True)
bench(fp8=True, lut=False)
bench(fp8=True, lut=True)
