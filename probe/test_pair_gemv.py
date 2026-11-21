"""Pair 中心 MXFP4 decode GEMV：正确性 + 速度（对照库内核 21us/expert）。"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _deq_nib(nib):
    """e2m1 -> f32，纯位运算构 fp16 位型（无查表/无 exp）。"""
    m = nib & 0x7
    sgn = (nib >> 3) & 0x1
    exp = 14 + (m >> 1)
    bits = (exp << 10) | ((m & 1) << 9)
    v = tl.where(m >= 2, bits, tl.where(m == 1, 0x3800, 0))
    v = v | (sgn << 15)
    return v.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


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
    per: tl.constexpr = (K // BK) // SPLIT
    acc = tl.zeros((BN,), tl.float32)
    for ci in range(kb * per, kb * per + per):
        k0 = ci * BK
        w = tl.load(
            W + e * W_E + n[:, None] * W_N + (k0 // 2) + tl.arange(0, BK // 2)[None, :],
            mask=mask_n[:, None], other=0,
        ).to(tl.int32)
        s = tl.load(
            S + e * S_E + n[:, None] * S_N + (k0 // 32) + tl.arange(0, BK // 32)[None, :],
            mask=mask_n[:, None], other=127,
        ).to(tl.int32)
        scf = (s << 23).to(tl.float32, bitcast=True)          # 位构造 2^(s-127)
        scf2 = tl.reshape(
            tl.broadcast_to(scf[:, :, None], (BN, BK // 32, BK // 32 and 16)),
            (BN, BK // 2),
        )
        lo = _deq_nib(w & 0xF)
        hi = _deq_nib((w >> 4) & 0xF)
        xe = tl.load(X + t * K + k0 + tl.arange(0, BK // 2) * 2).to(tl.float32)
        xo = tl.load(X + t * K + k0 + 1 + tl.arange(0, BK // 2) * 2).to(tl.float32)
        acc += tl.sum((lo * xe[None, :] + hi * xo[None, :]) * scf2, 1)
    tl.atomic_add(ACC + p * N + n, acc, mask=mask_n)


def main():
    dev = "musa"
    E, N, K, T, TOPK = 512, 640, 2560, 1, 10
    W = torch.randint(0, 256, (E, N, K // 2), device=dev, dtype=torch.uint8)
    S = torch.full((E, N, K // 32), 127, device=dev, dtype=torch.uint8)
    X = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (T * TOPK,), device=dev, dtype=torch.int32)
    ACC = torch.zeros(T * TOPK, N, device=dev, dtype=torch.float32)

    # 参考：按 dequant_mxfp4 语义逐专家反量化后做 matmul
    from sglang.srt.layers.quantization.mxfp4 import _dequant_mxfp4_to_bf16_torch

    ref = torch.zeros(T * TOPK, N, device=dev, dtype=torch.float32)
    for p in range(T * TOPK):
        e = int(ids[p])
        wd = _dequant_mxfp4_to_bf16_torch(W[e], S[e])        # [N, K]
        ref[p] = (X[int(p) // TOPK].float() @ wd.float().T)

    for bn, bk, sp in [(64, 512, 4), (64, 256, 8), (32, 512, 8), (128, 256, 4)]:
        ACC.zero_()
        grid = (T * TOPK, triton.cdiv(N, bn), sp)
        try:
            _pair_gemv[grid](
                W, S, X, ACC, ids, K, N, TOPK, bn, bk, sp,
                W.stride(0), W.stride(1), S.stride(0), S.stride(1),
            )
            torch.musa.synchronize()
            err = (ACC - ref).abs().max().item()
        except Exception as ex:
            print(f"  BN={bn} BK={bk} split={sp}: FAIL {type(ex).__name__}: {str(ex)[:70]}", flush=True)
            continue
        for _ in range(3):
            _pair_gemv[grid](W, S, X, ACC, ids, K, N, TOPK, bn, bk, sp,
                             W.stride(0), W.stride(1), S.stride(0), S.stride(1))
        torch.musa.synchronize()
        t0 = time.perf_counter()
        R = 50
        for _ in range(R):
            _pair_gemv[grid](W, S, X, ACC, ids, K, N, TOPK, bn, bk, sp,
                             W.stride(0), W.stride(1), S.stride(0), S.stride(1))
        torch.musa.synchronize()
        us = (time.perf_counter() - t0) / R * 1e6
        gb = T * TOPK * N * (K // 2) / 1e9
        print(f"  BN={bn:3d} BK={bk:3d} split={sp}: {us:7.1f}us  {gb/us*1e3:6.1f} GB/s  max_err={err:.4f}", flush=True)


main()
