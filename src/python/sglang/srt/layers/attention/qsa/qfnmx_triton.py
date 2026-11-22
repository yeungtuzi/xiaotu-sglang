"""QFNMX：QSA 稀疏注意力的 Triton 实现（decode，rows=1）。

替代本树在 MUSA 上走的 ``qsa_sparse_attention_reference``（逐行 Python + fp32 einsum）。
flash-decoding 结构：grid=(QH, SPLITS)，每 program 处理一段 topk，online softmax 累积，
第二个 kernel 按 split 归约。
"""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _split_kernel(
    q_ptr, k_ptr, v_ptr, slots_ptr, pacc_ptr, pm_ptr, pl_ptr,
    QH, KV, D, TOPK, SLOT_STRIDE, scale, SPLITS,
    BLOCK_D: tl.constexpr, BLOCK_K: tl.constexpr,
):
    h = tl.program_id(0)
    sp = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    q = tl.load(q_ptr + h * D + d).to(tl.float32)
    kv = h // (QH // KV)
    per = tl.cdiv(TOPK, SPLITS)
    k0 = sp * per
    k1 = tl.minimum(k0 + per, TOPK)

    m = -float("inf")
    l = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    for base in range(k0, k1, BLOCK_K):
        ks = base + tl.arange(0, BLOCK_K)
        mask = ks < k1
        slot = tl.load(slots_ptr + ks, mask=mask, other=-1)
        valid = (slot >= 0) & mask
        kk = tl.load(
            k_ptr + slot[:, None] * SLOT_STRIDE + kv * D + d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        s = tl.sum(kk * q[None, :], axis=1) * scale
        s = tl.where(valid, s, -float("inf"))
        m_new = tl.maximum(m, tl.max(s, axis=0))
        # 全无效块会让 m/m_new 都是 -inf，exp(-inf - -inf) = nan；用 -1e30 兜底
        m_c = tl.maximum(m, -1e30)
        mn_c = tl.maximum(m_new, -1e30)
        p = tl.where(valid, tl.exp(s - mn_c), 0.0)
        alpha = tl.exp(m_c - mn_c)
        l = l * alpha + tl.sum(p, axis=0)
        vv = tl.load(
            v_ptr + slot[:, None] * SLOT_STRIDE + kv * D + d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * vv, axis=0)
        m = m_new

    idx = (h * SPLITS + sp) * D + d
    tl.store(pacc_ptr + idx, acc)
    tl.store(pm_ptr + h * SPLITS + sp, m)
    tl.store(pl_ptr + h * SPLITS + sp, l)


@triton.jit
def _combine_kernel(
    pacc_ptr, pm_ptr, pl_ptr, out_ptr,
    QH, D, SPLITS,
    BLOCK_D: tl.constexpr, SPLITS_P: tl.constexpr,
):
    h = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    si = tl.arange(0, SPLITS_P)
    smask = si < SPLITS
    pm = tl.load(pm_ptr + h * SPLITS + si, mask=smask, other=-float("inf"))
    pl = tl.load(pl_ptr + h * SPLITS + si, mask=smask, other=0.0)
    M = tl.maximum(tl.max(pm, axis=0), -1e30)
    w = tl.where(pl > 0.0, tl.exp(pm - M), 0.0)
    tot = tl.sum(w * pl, axis=0)
    tot = tl.where(tot > 0.0, tot, 1.0)
    accs = tl.load(
        pacc_ptr + (h * SPLITS + si[:, None]) * D + d[None, :],
        mask=smask[:, None],
        other=0.0,
    )
    o = tl.sum(accs * w[:, None], axis=0) / tot
    tl.store(out_ptr + h * D + d, o.to(tl.bfloat16))


def qsa_sparse_decode_triton(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    scale: float,
    splits: int = 16,
    block_k: int = 16,
    scratch: Optional[dict] = None,
) -> torch.Tensor:
    """q [1, QH, D] bf16；k/v [S, KV, D] bf16；slots [1, TOPK] int32（-1 无效）。"""
    assert q.shape[0] == 1 and q.dim() == 3
    QH, D = int(q.shape[1]), int(q.shape[2])
    KV = int(k_cache.shape[1])
    TOPK = int(slots.shape[-1])
    scratch = scratch if scratch is not None else {}
    key = (q.device, QH, D, splits)
    b = scratch.get(key)
    if b is None:
        b = {
            "out": torch.empty((1, QH, D), dtype=q.dtype, device=q.device),
            "pacc": torch.empty(QH * splits * D, dtype=torch.float32, device=q.device),
            "pm": torch.empty(QH * splits, dtype=torch.float32, device=q.device),
            "pl": torch.empty(QH * splits, dtype=torch.float32, device=q.device),
            "slots": torch.empty(TOPK, dtype=torch.int32, device=q.device),
        }
        scratch[key] = b
    b["slots"].copy_(slots[0].reshape(-1).to(torch.int32))
    _split_kernel[(QH, splits)](
        q, k_cache, v_cache, b["slots"], b["pacc"], b["pm"], b["pl"],
        QH, KV, D, TOPK, int(k_cache.stride(0)), float(scale), splits,
        BLOCK_D=triton.next_power_of_2(D), BLOCK_K=block_k,
        num_warps=8, num_stages=1,
    )
    _combine_kernel[(QH,)](
        b["pacc"], b["pm"], b["pl"], b["out"],
        QH, D, splits,
        BLOCK_D=triton.next_power_of_2(D), SPLITS_P=triton.next_power_of_2(splits),
        num_warps=8, num_stages=1,
    )
    return b["out"]


# ==================== packed 版本：输入是生产路径已 compact 的 [capacity, KV, D] ====================

@triton.jit
def _packed_split_kernel(
    q_ptr, k_ptr, v_ptr, valid_ptr, pacc_ptr, pm_ptr, pl_ptr,
    QH, KV, D, SLOT_STRIDE, scale, SPLITS,
    BLOCK_D: tl.constexpr, BLOCK_K: tl.constexpr,
):
    h = tl.program_id(0)
    sp = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    q = tl.load(q_ptr + h * D + d).to(tl.float32)
    kv = h // (QH // KV)

    valid = tl.load(valid_ptr).to(tl.int32)
    per = tl.cdiv(valid, SPLITS)
    k0 = sp * per
    k1 = tl.minimum(valid, k0 + per)

    m = -float("inf")
    l = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    for base in range(k0, k1, BLOCK_K):
        ks = base + tl.arange(0, BLOCK_K)
        mask = ks < k1
        kk = tl.load(
            k_ptr + ks[:, None] * SLOT_STRIDE + kv * D + d[None, :],
            mask=mask[:, None], other=0.0,
        ).to(tl.float32)
        s = tl.sum(kk * q[None, :], axis=1) * scale
        s = tl.where(mask, s, -float("inf"))
        m_new = tl.maximum(m, tl.max(s, axis=0))
        m_c = tl.maximum(m, -1e30)
        mn_c = tl.maximum(m_new, -1e30)
        p = tl.where(mask, tl.exp(s - mn_c), 0.0)
        alpha = tl.exp(m_c - mn_c)
        l = l * alpha + tl.sum(p, axis=0)
        vv = tl.load(
            v_ptr + ks[:, None] * SLOT_STRIDE + kv * D + d[None, :],
            mask=mask[:, None], other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * vv, axis=0)
        m = m_new

    idx = (h * SPLITS + sp) * D + d
    tl.store(pacc_ptr + idx, acc)
    tl.store(pm_ptr + h * SPLITS + sp, m)
    tl.store(pl_ptr + h * SPLITS + sp, l)


def qsa_packed_decode_triton(
    q: torch.Tensor,
    packed_k: torch.Tensor,
    packed_v: torch.Tensor,
    valid_counts: torch.Tensor,
    scale: float,
    splits: int = 16,
    block_k: int = 16,
    scratch: Optional[dict] = None,
) -> torch.Tensor:
    """q [1, QH, D]；packed_k/packed_v [cap, KV, D]（前 valid_counts[0] 行有效）。"""
    assert q.shape[0] == 1 and q.dim() == 3
    QH, D = int(q.shape[1]), int(q.shape[2])
    KV = int(packed_k.shape[1])
    scratch = scratch if scratch is not None else {}
    key = (q.device, QH, D, splits)
    b = scratch.get(key)
    if b is None:
        b = {
            "out": torch.empty((1, QH, D), dtype=q.dtype, device=q.device),
            "pacc": torch.empty(QH * splits * D, dtype=torch.float32, device=q.device),
            "pm": torch.empty(QH * splits, dtype=torch.float32, device=q.device),
            "pl": torch.empty(QH * splits, dtype=torch.float32, device=q.device),
        }
        scratch[key] = b
    _packed_split_kernel[(QH, splits)](
        q, packed_k, packed_v, valid_counts, b["pacc"], b["pm"], b["pl"],
        QH, KV, D, int(packed_k.stride(0)), float(scale), splits,
        BLOCK_D=triton.next_power_of_2(D), BLOCK_K=block_k,
        num_warps=8, num_stages=1,
    )
    _combine_kernel[(QH,)](
        b["pacc"], b["pm"], b["pl"], b["out"],
        QH, D, splits,
        BLOCK_D=triton.next_power_of_2(D), SPLITS_P=triton.next_power_of_2(splits),
        num_warps=8, num_stages=1,
    )
    return b["out"]
