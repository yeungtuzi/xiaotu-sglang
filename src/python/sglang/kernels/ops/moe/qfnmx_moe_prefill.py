"""QFNMX MoE prefill：Triton 分块 GEMM + 内核内向量化 MXFP4 反量化。

流程：moe_align_block_size -> gate_up GEMM -> silu*up -> down GEMM -> 加权求和。
数值已在 probe/triton_moe_prefill_v2.py 验证（rel_err 1.3e-06，45 TFLOPS）。
"""
import torch
import triton
import triton.language as tl

BM = 128
BN = 64
BK = 32
NW = 8
NS = 3


@triton.jit
def _moe_gemm_sorted(
    A, W, S, SORTED, EIDS, ACC,
    K: tl.constexpr, N: tl.constexpr, TOPK: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NP: tl.constexpr,
    BY_POS: tl.constexpr, W_E, W_N, S_E, S_N,
):
    """A[P,K] fp16（按 pair 索引，行号 = SORTED 给出的 pair idx）；W[E,N,K/8] int32。"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    e = tl.load(EIDS + pid_m)
    pos = pid_m * BM + tl.arange(0, BM)
    rows = tl.load(SORTED + pos)
    valid = rows < NP
    rows_s = tl.where(valid, rows, 0)
    arow = tl.where(BY_POS, pos, rows_s // TOPK)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    j = tl.arange(0, 8)[None, None, :]
    for k0 in range(0, K, BK):
        a = tl.load(A + arow[:, None] * K + k0 + tl.arange(0, BK)[None, :],
                    mask=valid[:, None], other=0.0)
        w32 = tl.load(W + e * W_E + cols[:, None] * W_N + (k0 // 8) + tl.arange(0, BK // 8)[None, :])
        byte = (w32[:, :, None] >> (8 * (j // 2))) & 0xFF
        nib = (byte >> (4 * (j % 2))) & 0xF
        m = nib & 7
        sgn = (nib >> 3) & 1
        bits = ((14 + (m >> 1)) << 10) | ((m & 1) << 9)
        bits = tl.where(m >= 2, bits, tl.where(m == 1, 0x3800, 0)) | (sgn << 15)
        sc = tl.load(S + e * S_E + cols[:, None] * S_N + (k0 // 32) + tl.arange(0, BK // 32)[None, :]).to(tl.int32)
        sc3 = tl.reshape(tl.broadcast_to(sc[:, :, None], (BN, BK // 32, 4)), (BN, BK // 8, 1))
        bits = bits + ((sc3 - 127) << 10)
        w = tl.reshape(bits.to(tl.uint16), (BN, BK)).to(tl.float16, bitcast=True)
        acc += tl.dot(a.to(tl.float16), tl.trans(w))
    tl.store(ACC + pos[:, None] * N + cols[None, :], acc.to(ACC.dtype.element_ty),
             mask=valid[:, None])


@triton.jit
def _act_kernel(ACC, OUT, I: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    mask = i < I
    g = tl.load(ACC + p * (2 * I) + i, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(ACC + p * (2 * I) + I + i, mask=mask, other=0.0).to(tl.float32)
    s = g / (1.0 + tl.exp2(-1.4426950408889634 * g))
    tl.store(OUT + p * I + i, (s * u).to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _down_store(ACC, Y, SORTED, H: tl.constexpr, TOPK: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, NP: tl.constexpr):
    """把位置序的 down 结果写回 pair 序：Y[rows] = ACC[pos]"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pos = pid_m * BM + tl.arange(0, BM)
    rows = tl.load(SORTED + pos)
    valid = rows < NP
    cols = pid_n * BN + tl.arange(0, BN)
    v = tl.load(ACC + pos[:, None] * H + cols[None, :], mask=valid[:, None], other=0.0)
    tl.store(Y + rows[:, None] * H + cols[None, :], v, mask=valid[:, None])


@triton.jit
def _sum_pairs(Y, WTS, OUT, K: tl.constexpr, TOPK: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = k < K
    acc = tl.zeros((BLOCK,), tl.float32)
    for j in range(TOPK):
        p = t * TOPK + j
        w = tl.load(WTS + p)
        acc += tl.load(Y + p * K + k, mask=mask, other=0.0) * w
    tl.store(OUT + t * K + k, acc.to(OUT.dtype.element_ty), mask=mask)


def moe_prefill(x, topk_weights, topk_ids, w13, s13, w2, s2, num_experts, scaling=1.0):
    """x: [T, H]; topk_ids/weights: [T, TOPK]; 返回 [T, H]。"""
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    T, H = x.shape
    TOPK = topk_ids.shape[1]
    E, N2, K8 = w13.shape
    I = N2 // 2
    P = T * TOPK
    dev = x.device

    w13_32 = w13.view(torch.int32) if w13.dtype == torch.uint8 else w13
    w2_32 = w2.view(torch.int32) if w2.dtype == torch.uint8 else w2

    sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids.to(torch.int32), BM, E)
    num_post = int(num_post.item()) if torch.is_tensor(num_post) else int(num_post)
    nblk = (num_post + BM - 1) // BM

    acc = torch.zeros(nblk * BM, N2, device=dev, dtype=torch.float16)
    _moe_gemm_sorted[(nblk, triton.cdiv(N2, BN))](
        x, w13_32, s13, sorted_ids, expert_ids, acc,
        H, N2, TOPK, BM, BN, BK, P, False,
        w13_32.stride(0), w13_32.stride(1), s13.stride(0), s13.stride(1),
        num_warps=NW, num_stages=NS,
    )
    act = torch.zeros(nblk * BM, I, device=dev, dtype=torch.float16)
    _act_kernel[(nblk * BM,)](acc, act, I, triton.next_power_of_2(I), num_warps=4)

    ydown = torch.zeros(nblk * BM, H, device=dev, dtype=torch.float16)
    _moe_gemm_sorted[(nblk, triton.cdiv(H, BN))](
        act, w2_32, s2, sorted_ids, expert_ids, ydown,
        I, H, TOPK, BM, BN, BK, P, True,
        w2_32.stride(0), w2_32.stride(1), s2.stride(0), s2.stride(1),
        num_warps=NW, num_stages=NS,
    )
    y = torch.zeros(P, H, device=dev, dtype=torch.float16)
    _down_store[(nblk, triton.cdiv(H, 64))](ydown, y, sorted_ids, H, TOPK, BM, 64, P)

    out = torch.empty(T, H, device=dev, dtype=x.dtype)
    _sum_pairs[(T, triton.cdiv(H, 1024))](y, topk_weights.reshape(-1).float(), out, H, TOPK, 1024)
    if scaling != 1.0:
        out = out * scaling
    return out
