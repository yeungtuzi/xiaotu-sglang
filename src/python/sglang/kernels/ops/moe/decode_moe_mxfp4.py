"""Pair 中心 MXFP4 decode MoE：gate_up → act → down → 加权求和（4 kernel）。"""
import torch
import triton
import triton.language as tl


@triton.jit
def _deq(nib):
    """e2m1 -> fp16（位构造，无查表无 exp）。"""
    m = nib & 0x7
    sgn = (nib >> 3) & 0x1
    bits = ((14 + (m >> 1)) << 10) | ((m & 1) << 9)
    v = tl.where(m >= 2, bits, tl.where(m == 1, 0x3800, 0)) | (sgn << 15)
    return v.to(tl.uint16).to(tl.float16, bitcast=True)


@triton.jit
def _gemv(W, S, X, ACC, IDS, K: tl.constexpr, N: tl.constexpr,
          TOPK: tl.constexpr, KX: tl.constexpr, BN: tl.constexpr, BKL: tl.constexpr,
          SPLIT: tl.constexpr, W_E, W_N, S_E, S_N, BY_PAIR: tl.constexpr):
    """ACC[p, n] += sum_k X[t, k] * W[e(p), n, k]"""
    p = tl.program_id(0)
    nb = tl.program_id(1)
    kb = tl.program_id(2)
    e = tl.load(IDS + p)
    t = p if BY_PAIR else p // TOPK
    n = nb * BN + tl.arange(0, BN)
    mask_n = n < N
    _total: tl.constexpr = K // BKL
    per: tl.constexpr = (_total + SPLIT - 1) // SPLIT
    acc = tl.zeros((BN, BKL), tl.float32)
    for ci in range(kb * per, tl.minimum(kb * per + per, _total)):
        k0 = ci * BKL
        w = tl.load(
            W + e * W_E + n[:, None] * W_N + (k0 // 2) + tl.arange(0, BKL // 2)[None, :],
            mask=mask_n[:, None], other=0,
        ).to(tl.int32)
        wt = tl.interleave(_deq(w & 0xF), _deq((w >> 4) & 0xF)).to(tl.float32)
        s = tl.load(
            S + e * S_E + n[:, None] * S_N + (k0 // 32) + tl.arange(0, BKL // 32)[None, :],
            mask=mask_n[:, None], other=127,
        ).to(tl.int32)
        sc2 = tl.reshape(
            tl.broadcast_to((s << 23).to(tl.float32, bitcast=True)[:, :, None],
                            (BN, BKL // 32, 32)), (BN, BKL))
        xt = tl.load(X + t * KX + k0 + tl.arange(0, BKL)).to(tl.float32)
        acc += wt * sc2 * xt[None, :]
    tl.atomic_add(ACC + p * N + n, tl.sum(acc, 1), mask=mask_n)


@triton.jit
def _act(ACC, OUT, I: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    mask = i < I
    g = tl.load(ACC + p * (2 * I) + i, mask=mask, other=0.0)
    u = tl.load(ACC + p * (2 * I) + I + i, mask=mask, other=0.0)
    s = g / (1.0 + tl.exp2(-1.4426950408889634 * g))
    tl.store(OUT + p * I + i, s * u, mask=mask)


@triton.jit
def _sum_pairs(Y, WTS, OUT, T: tl.constexpr, K: tl.constexpr, TOPK: tl.constexpr,
               BLOCK: tl.constexpr):
    t = tl.program_id(0)
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = k < K
    acc = tl.zeros((BLOCK,), tl.float32)
    for j in range(TOPK):
        p = t * TOPK + j
        w = tl.load(WTS + p)
        acc += tl.load(Y + p * K + k, mask=mask, other=0.0) * w
    tl.store(OUT + t * K + k, acc.to(OUT.dtype.element_ty), mask=mask)


def decode_moe_mxfp4(x, topk_ids, topk_weights, w13, s13, w2, s2, cfg=None):
    """x: [T, H] bf16/fp16；topk_ids: [T, TOPK] int32；返回 [T, H]。"""
    T, H = x.shape
    TOPK = topk_ids.shape[1]
    E, N13, KH = w13.shape          # N13 = 2I, KH = H/2
    I = N13 // 2
    P = T * TOPK
    dev = x.device
    acc13 = torch.zeros(P, N13, device=dev, dtype=torch.float32)
    act = torch.empty(P, I, device=dev, dtype=torch.float32)
    y = torch.zeros(P, H, device=dev, dtype=torch.float32)
    out = torch.empty(T, H, device=dev, dtype=x.dtype)
    ids = topk_ids.reshape(-1).to(torch.int32)
    wts = topk_weights.reshape(-1).to(torch.float32)

    bn, bkl, sp = cfg or (16, 64, 40)
    _gemv[(P, triton.cdiv(N13, bn), sp)](
        w13, s13, x, acc13, ids, H, N13, TOPK, H, bn, bkl, sp,
        w13.stride(0), w13.stride(1), s13.stride(0), s13.stride(1), False,
    )
    _act[(P,)](acc13, act, I, triton.next_power_of_2(I))
    bn2, bkl2, sp2 = (32, 32, 5)
    _gemv[(P, triton.cdiv(H, bn2), sp2)](
        w2, s2, act, y, ids, I, H, TOPK, I, bn2, bkl2, sp2,
        w2.stride(0), w2.stride(1), s2.stride(0), s2.stride(1), True,
    )
    _sum_pairs[(T, triton.cdiv(H, 1024))](y, wts, out, T, H, TOPK, 1024)
    return out




def pair_fused_experts(x, w13, w2, topk_weights, topk_ids, s13, s2, scaling=1.0):
    """QFNMX_MOE_PAIR: decode 的 pair 中心 MXFP4 MoE。"""
    out = decode_moe_mxfp4(x, topk_ids, topk_weights, w13, s13, w2, s2)
    if scaling != 1.0:
        out = out * scaling
    return out
