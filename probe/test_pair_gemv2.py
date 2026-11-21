"""Pair GEMV v2：tl.interleave + 连续 X 加载 + 位构造尺度。"""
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
def _pair_gemv(W, S, X, ACC, IDS, K: tl.constexpr, N: tl.constexpr,
               TOPK: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               SPLIT: tl.constexpr, W_E, W_N, S_E, S_N):
    p = tl.program_id(0)
    nb = tl.program_id(1)
    kb = tl.program_id(2)
    e = tl.load(IDS + p)
    t = p // TOPK
    n = nb * BN + tl.arange(0, BN)
    mask_n = n < N
    _total: tl.constexpr = K // BK
    per: tl.constexpr = (_total + SPLIT - 1) // SPLIT
    acc = tl.zeros((BN,), tl.float32)
    for ci in range(kb * per, tl.minimum(kb * per + per, _total)):
        k0 = ci * BK
        w = tl.load(
            W + e * W_E + n[:, None] * W_N + (k0 // 2) + tl.arange(0, BK // 2)[None, :],
            mask=mask_n[:, None], other=0,
        ).to(tl.int32)
        s = tl.load(
            S + e * S_E + n[:, None] * S_N + (k0 // 32) + tl.arange(0, BK // 32)[None, :],
            mask=mask_n[:, None], other=127,
        ).to(tl.int32)
        wt = tl.interleave(_deq(w & 0xF), _deq((w >> 4) & 0xF))       # [BN, BK] fp16
        xt = tl.load(X + t * K + k0 + tl.arange(0, BK)).to(tl.float16)
        scf = (s << 23).to(tl.float32, bitcast=True)                  # [BN, BK//32]
        sc2 = tl.reshape(tl.broadcast_to(scf[:, :, None], (BN, BK // 32, 32)), (BN, BK))
        acc += tl.sum(wt.to(tl.float32) * xt[None, :].to(tl.float32) * sc2, 1)
    tl.atomic_add(ACC + p * N + n, acc, mask=mask_n)


def main():
    dev = "musa"
    E, N, K, T, TOPK = 512, 640, 2560, 1, 10
    W = torch.randint(0, 256, (E, N, K // 2), device=dev, dtype=torch.uint8)
    S = torch.full((E, N, K // 32), 127, device=dev, dtype=torch.uint8)
    X = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (T * TOPK,), device=dev, dtype=torch.int32)
    ACC = torch.zeros(T * TOPK, N, device=dev, dtype=torch.float32)

    from sglang.srt.layers.quantization.mxfp4 import _dequant_mxfp4_to_bf16_torch

    ref = torch.zeros(T * TOPK, N, device=dev, dtype=torch.float32)
    for p in range(T * TOPK):
        wd = _dequant_mxfp4_to_bf16_torch(W[int(ids[p])], S[int(ids[p])])
        ref[p] = X[0].float() @ wd.float().T

    for bn, bk, sp in [(64, 512, 5), (128, 512, 5), (256, 512, 5), (128, 256, 10), (64, 1024, 5)]:
        ACC.zero_()
        grid = (T * TOPK, triton.cdiv(N, bn), sp)
        args = (W, S, X, ACC, ids, K, N, TOPK, bn, bk, sp,
                W.stride(0), W.stride(1), S.stride(0), S.stride(1))
        try:
            _pair_gemv[grid](*args)
            torch.musa.synchronize()
            err = (ACC - ref).abs().max().item()
        except Exception as ex:
            print(f"  BN={bn} BK={bk}: FAIL {type(ex).__name__}: {str(ex)[:70]}", flush=True)
            continue
        for _ in range(3):
            _pair_gemv[grid](*args)
        torch.musa.synchronize()
        t0 = time.perf_counter()
        R = 50
        for _ in range(R):
            _pair_gemv[grid](*args)
        torch.musa.synchronize()
        us = (time.perf_counter() - t0) / R * 1e6
        gb = T * TOPK * N * (K // 2) / 1e9
        print(f"  BN={bn:3d} BK={bk:4d} split={sp}: {us:7.1f}us  {gb/us*1e3:6.1f} GB/s  err={err:.4f}", flush=True)


main()
