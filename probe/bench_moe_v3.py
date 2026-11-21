"""MXFP4 decode GEMV：算术反量化 vs 字节LUT(packed bf16) ，含 split-K。"""
import time

import torch
import triton
import triton.language as tl

dev = "musa"
K, N = 2560, 1280
EXPERTS, LAYERS = 10, 48

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def build_lut():
    import struct
    vals = []
    for b in range(256):
        lo = E2M1[b & 0xF]
        hi = E2M1[(b >> 4) & 0xF]
        lo_b = struct.unpack("<H", struct.pack("<e", lo))[0]
        hi_b = struct.unpack("<H", struct.pack("<e", hi))[0]
        vals.append(lo_b | (hi_b << 16))
    return torch.tensor(vals, dtype=torch.int32, device=dev)


@triton.jit
def _deq_arith(nib):
    i = nib.to(tl.int32)
    sign = (i >> 3) & 1
    ex = (i >> 1) & 3
    man = i & 1
    val_s = 0.5 * man.to(tl.float32)
    val_n = tl.exp2(ex.to(tl.float32)) * (1.0 + 0.5 * man.to(tl.float32))
    v = tl.where(ex == 0, val_s, val_n)
    return tl.where(sign == 1, -v, v)


@triton.jit
def _gemv(X, W, S, LUT, OUT, K_: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
          USE_LUT: tl.constexpr, SPLIT: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    k_start = pid_k * (K_ // SPLIT)
    acc = tl.zeros((BN,), tl.float32)
    for kk in range(k_start, k_start + K_ // SPLIT, BK):
        rows = offs_n[:, None] * (K_ // 2) + (kk // 2) + tl.arange(0, BK // 2)[None, :]
        packed = tl.load(W + rows).to(tl.int32)
        sc = tl.load(S + offs_n * (K_ // 32) + (kk // 32))
        scf = tl.exp2(sc.to(tl.float32) - 127.0)
        xv = tl.load(X + kk + tl.arange(0, BK)).to(tl.float32)
        if USE_LUT:
            pair = tl.load(LUT + packed)
            lo = (pair & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            hi = (pair >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        else:
            lo = _deq_arith(packed & 0x0F)
            hi = _deq_arith((packed >> 4) & 0x0F)
        x2 = xv.reshape(BK // 2, 2)
        contrib = lo * x2[:, 0][None, :] + hi * x2[:, 1][None, :]
        acc += tl.sum(contrib, 1) * scf
    if SPLIT > 1:
        tl.atomic_add(OUT + offs_n, acc)
    else:
        tl.store(OUT + offs_n, acc)


def bench(use_lut, BN, BK, SPLIT):
    X = torch.randn(K, device=dev, dtype=torch.bfloat16)
    W = torch.randint(0, 256, (N, K // 2), device=dev, dtype=torch.uint8)
    S = torch.full((N, K // 32), 127, device=dev, dtype=torch.uint8)
    LUT = build_lut()
    grid = (N // BN, SPLIT)
    fn = lambda: _gemv[grid](X, W, S, LUT, OUT, K, BN=BN, BK=BK, USE_LUT=use_lut, SPLIT=SPLIT)
    OUT = torch.zeros(N, device=dev, dtype=torch.float32)
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    n = EXPERTS * LAYERS
    t0 = time.perf_counter()
    for _ in range(n):
        if SPLIT > 1:
            OUT.zero_()
        fn()
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    gb = N * (K // 2) * n / 1e9
    print(f"  lut={int(use_lut)} BN={BN:3d} BK={BK:3d} split={SPLIT}: "
          f"{ms/n*1e3:7.1f}us/experts-matmul  {gb/ms*1e3:6.1f} GB/s", flush=True)


print(f"per expert w1 = {N*(K//2)/1e6:.2f} MB; 480 expert-matmuls per step", flush=True)
for bn, bk, sp in [(64, 128, 1), (128, 128, 1), (128, 256, 2), (256, 256, 4), (64, 256, 4)]:
    bench(False, bn, bk, sp)
    bench(True, bn, bk, sp)
