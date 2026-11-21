"""Pair 中心 MXFP4 decode GEMV：fp8 tensor-core 版 vs FMA 版。"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _deq(nib):
    m = nib & 0x7
    sgn = (nib >> 3) & 0x1
    bits = ((14 + (m >> 1)) << 10) | ((m & 1) << 9)
    v = tl.where(m >= 2, bits, tl.where(m == 1, 0x3800, 0)) | (sgn << 15)
    return v.to(tl.uint16).to(tl.float16, bitcast=True)


@triton.jit
def _gemv_fp8(W, S, X, ACC, IDS, K: tl.constexpr, N: tl.constexpr,
              TOPK: tl.constexpr, BN: tl.constexpr, BKL: tl.constexpr,
              SPLIT: tl.constexpr, W_E, W_N, S_E, S_N):
    """反量化->fp8，tl.dot 走 tensor core（M 补到 16）。"""
    p = tl.program_id(0)
    nb = tl.program_id(1)
    kb = tl.program_id(2)
    e = tl.load(IDS + p)
    t = p // TOPK
    n = nb * BN + tl.arange(0, BN)
    mask_n = n < N
    _total: tl.constexpr = K // BKL
    per: tl.constexpr = (_total + SPLIT - 1) // SPLIT
    acc = tl.zeros((16, BN), tl.float32)
    for ci in range(kb * per, tl.minimum(kb * per + per, _total)):
        k0 = ci * BKL
        w = tl.load(
            W + e * W_E + n[:, None] * W_N + (k0 // 2) + tl.arange(0, BKL // 2)[None, :],
            mask=mask_n[:, None], other=0,
        ).to(tl.int32)
        wt = tl.interleave(_deq(w & 0xF), _deq((w >> 4) & 0xF)).to(tl.float32)   # [BN,BKL]
        s = tl.load(
            S + e * S_E + n[:, None] * S_N + (k0 // 32) + tl.arange(0, BKL // 32)[None, :],
            mask=mask_n[:, None], other=127,
        ).to(tl.int32)
        sc2 = tl.reshape(
            tl.broadcast_to((s << 23).to(tl.float32, bitcast=True)[:, :, None],
                            (BN, BKL // 32, 32)), (BN, BKL))
        wf8 = (wt * sc2).to(tl.float8e4nv)                                        # [BN,BKL]
        xt = tl.load(X + t * K + k0 + tl.arange(0, BKL)).to(tl.float32)
        xf8 = tl.broadcast_to(xt.to(tl.float8e4nv)[None, :], (16, BKL))
        acc += tl.dot(xf8, tl.trans(wf8))
    tl.atomic_add(ACC + p * N + n, tl.sum(acc, 0), mask=mask_n)


def main():
    dev = "musa"
    E, N, K, T, TOPK = 512, 640, 2560, 1, 10
    W = torch.randint(0, 256, (E, N, K // 2), device=dev, dtype=torch.uint8)
    S = torch.full((E, N, K // 32), 127, device=dev, dtype=torch.uint8)
    X = torch.randn(T, K, device=dev, dtype=torch.bfloat16) * 0.1
    ids = torch.randint(0, E, (T * TOPK,), device=dev, dtype=torch.int32)
    ACC = torch.zeros(T * TOPK, N, device=dev, dtype=torch.float32)

    from sglang.srt.layers.quantization.mxfp4 import _dequant_mxfp4_to_bf16_torch

    ref = torch.zeros(T * TOPK, N, device=dev, dtype=torch.float32)
    for p in range(T * TOPK):
        wd = _dequant_mxfp4_to_bf16_torch(W[int(ids[p])], S[int(ids[p])])
        ref[p] = X[0].float() @ wd.float().T

    for bn, bkl, sp in [(64, 128, 20), (64, 256, 10), (128, 128, 20), (32, 128, 20)]:
        ACC.zero_()
        grid = (T * TOPK, triton.cdiv(N, bn), sp)
        args = (W, S, X, ACC, ids, K, N, TOPK, bn, bkl, sp,
                W.stride(0), W.stride(1), S.stride(0), S.stride(1))
        try:
            _gemv_fp8[grid](*args)
            torch.musa.synchronize()
            rel = (ACC - ref).abs().max().item() / ref.abs().max().item()
        except Exception as ex:
            print(f"  BN={bn} BKL={bkl}: FAIL {type(ex).__name__}: {str(ex)[:80]}", flush=True)
            continue
        for _ in range(3):
            _gemv_fp8[grid](*args)
        torch.musa.synchronize()
        t0 = time.perf_counter()
        R = 50
        for _ in range(R):
            _gemv_fp8[grid](*args)
        torch.musa.synchronize()
        us = (time.perf_counter() - t0) / R * 1e6
        print(f"  fp8tc BN={bn:3d} BKL={bkl:4d} split={sp:2d}: {us:7.1f}us rel_err={rel:.2e}", flush=True)


main()
