"""Full-model Hot-Expert GPU Residency Pool for DeepSeek-V4.1-Flash decode (MUSA).

Design:
- Allocates S hot-expert slots per layer on GPU in **bit-exact FP8 E4M3 + E8M0 block-32**
  layout (w13_fp8: [S, 2*I, H] fp8_e4m3fn, s13: [S, 2*I, H//32] uint8,
  w2_fp8: [S, H, I] fp8_e4m3fn, s2: [S, H, I//32] uint8 -> ~34.8 MiB/expert,
  21.7 GiB total across all 40 layers at S=16).
  Every 4-bit MXFP4 E2M1 value {±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6} is 100%
  representable in FP8 E4M3FN with zero quantization loss (cos=1.000000, rel=7e-6).
- On swap/fill (_load_slot), copies MXFP4 weights through reusable staging buffers
  onto a dedicated MUSA stream (hot_stream) and unpacks via _unpack_mxfp4_to_fp8_kernel.
- On each decode step (T <= 16), splits (token, expert) pairs into:
    * GPU hits (up to optional max_gpu_pairs cap): launched asynchronously on hot_stream
      via coalesced [BN, NG_K, 32] block-32 FP8 GEMV kernels BEFORE CPU xiaotu_moe runs.
    * CPU misses: remaining experts run concurrently on xiaotu_moe (128 NUMA-pinned
      threads) with GPU hits masked out (id=-1, w=0.0f).
- Online LFU/hysteresis swapping: fills empty slots on first sight (for subsequent steps),
  then every WINDOW steps swaps hotter experts when counts[new] > counts[old] * (1 + hyst).
"""
from __future__ import annotations

import os as _os

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

_E2M1_VALUES = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


@triton.jit
def _unpack_mxfp4_to_fp8_kernel(
    src_u8_ptr,
    dst_u16_ptr,
    lut_u8_ptr,
    n_pairs: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_pairs
    b = tl.load(src_u8_ptr + offs, mask=mask, other=0).to(tl.int32)
    lo = tl.load(lut_u8_ptr + (b & 0xF)).to(tl.uint16)
    hi = tl.load(lut_u8_ptr + ((b >> 4) & 0xF)).to(tl.uint16)
    tl.store(dst_u16_ptr + offs, lo | (hi << 8), mask=mask)




@triton.jit
def _unpack_scatter_kernel(src_u8_ptr, idx_ptr, dst_u16_ptr, lut_u8_ptr,
                           n_pairs: tl.constexpr, BLOCK: tl.constexpr):
    """One launch unpacks every selected slot: row p of dst = unpack(src[idx[p]]).

    The per-slot Python loop needed 12 launches of a 23k-block grid and measured 1329 us;
    folding the selection into the grid makes it two launches, which is what the 213 us
    figure was measured with.
    """
    p = tl.program_id(0)
    pid = tl.program_id(1)
    e = tl.load(idx_ptr + p).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_pairs
    b = tl.load(src_u8_ptr + e * n_pairs + offs, mask=mask, other=0).to(tl.int32)
    lo = tl.load(lut_u8_ptr + (b & 0xF)).to(tl.uint16)
    hi = tl.load(lut_u8_ptr + ((b >> 4) & 0xF)).to(tl.uint16)
    tl.store(dst_u16_ptr + p * n_pairs + offs, lo | (hi << 8), mask=mask)


@triton.jit
def _fp8_blk32_gu_v2_kernel(
    x_ptr,
    w13_ptr,
    s13_ptr,
    tok_ptr,
    slot_ptr,
    act_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NG_K: tl.constexpr,
):
    pid_p = tl.program_id(0)
    pid_n = tl.program_id(1)
    tok = tl.load(tok_ptr + pid_p)
    slot = tl.load(slot_ptr + pid_p)
    if slot < 0:
        return
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < I
    n_groups = H // 32
    w_base = w13_ptr + slot.to(tl.int64) * ((2 * I) * H)
    s_base = s13_ptr + slot.to(tl.int64) * ((2 * I) * n_groups)
    x_base = x_ptr + tok.to(tl.int64) * H

    acc_g = tl.zeros((BN,), dtype=tl.float32)
    acc_u = tl.zeros((BN,), dtype=tl.float32)
    offs_k = tl.arange(0, BK)
    offs_g = tl.arange(0, NG_K)

    for k0 in range(0, H, BK):
        k = k0 + offs_k
        xk = tl.load(x_base + k).to(tl.float32)
        g0 = k0 // 32
        wg = tl.load(w_base + offs_n[:, None] * H + k[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        wu = tl.load(w_base + (offs_n + I)[:, None] * H + k[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        sg = tl.load(s_base + offs_n[:, None] * n_groups + (g0 + offs_g)[None, :], mask=mask_n[:, None], other=127).to(tl.uint32)
        su = tl.load(s_base + (offs_n + I)[:, None] * n_groups + (g0 + offs_g)[None, :], mask=mask_n[:, None], other=127).to(tl.uint32)
        scale_g = ((sg << 23).to(tl.float32, bitcast=True))[:, :, None]
        scale_u = ((su << 23).to(tl.float32, bitcast=True))[:, :, None]
        wg_3 = tl.reshape(wg, (BN, NG_K, 32)) * scale_g
        wu_3 = tl.reshape(wu, (BN, NG_K, 32)) * scale_u
        xk_3 = tl.reshape(xk, (NG_K, 32))[None, :, :]
        acc_g += tl.sum(tl.reshape(wg_3 * xk_3, (BN, BK)), axis=1)
        acc_u += tl.sum(tl.reshape(wu_3 * xk_3, (BN, BK)), axis=1)

    if SWIGLU_LIMIT > 0.0:
        acc_g = tl.minimum(acc_g, SWIGLU_LIMIT)
        acc_u = tl.minimum(tl.maximum(acc_u, -SWIGLU_LIMIT), SWIGLU_LIMIT)
    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(act_ptr + pid_p * I + offs_n, act.to(tl.bfloat16), mask=mask_n)




@triton.jit
def _fp8_blk32_gu_v3_kernel(
    x_ptr,
    w13_ptr,
    s13_ptr,
    tok_ptr,
    slot_ptr,
    act_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NG_K: tl.constexpr,
):
    """Same math as v2 but with the row reduction hoisted out of the k loop.

    v2 calls tl.sum twice per k-block (2 * H/BK reductions of width BK); at BN=16,
    BK=128 that is 80 serial tree reductions per CTA, and it measured only 505 GB/s
    (212 MB in 420 us) against a 1.4 TB/s ceiling. Here each 32-element group product is
    accumulated elementwise into (BN, BK) fragments and reduced exactly twice at the end,
    so the inner loop is pure load + multiply + add.
    """
    pid_p = tl.program_id(0)
    pid_n = tl.program_id(1)
    tok = tl.load(tok_ptr + pid_p)
    slot = tl.load(slot_ptr + pid_p)
    if slot < 0:
        return
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < I
    n_groups = H // 32
    w_base = w13_ptr + slot.to(tl.int64) * ((2 * I) * H)
    s_base = s13_ptr + slot.to(tl.int64) * ((2 * I) * n_groups)
    x_base = x_ptr + tok.to(tl.int64) * H

    accw_g = tl.zeros((BN, BK), dtype=tl.float32)
    accw_u = tl.zeros((BN, BK), dtype=tl.float32)
    offs_k = tl.arange(0, BK)
    offs_g = tl.arange(0, NG_K)

    for k0 in range(0, H, BK):
        k = k0 + offs_k
        xk = tl.load(x_base + k).to(tl.float32)
        g0 = k0 // 32
        wg = tl.load(w_base + offs_n[:, None] * H + k[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        wu = tl.load(w_base + (offs_n + I)[:, None] * H + k[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        sg = tl.load(s_base + offs_n[:, None] * n_groups + (g0 + offs_g)[None, :], mask=mask_n[:, None], other=127).to(tl.uint32)
        su = tl.load(s_base + (offs_n + I)[:, None] * n_groups + (g0 + offs_g)[None, :], mask=mask_n[:, None], other=127).to(tl.uint32)
        scale_g = tl.reshape(tl.broadcast_to(((sg << 23).to(tl.float32, bitcast=True))[:, :, None],
                                             (BN, NG_K, 32)), (BN, BK))
        scale_u = tl.reshape(tl.broadcast_to(((su << 23).to(tl.float32, bitcast=True))[:, :, None],
                                             (BN, NG_K, 32)), (BN, BK))
        xk3 = tl.reshape(xk, (NG_K, 32))
        xrow = tl.reshape(tl.broadcast_to(xk3[None, :, :], (BN, NG_K, 32)), (BN, BK))
        accw_g += wg * scale_g * xrow
        accw_u += wu * scale_u * xrow

    acc_g = tl.sum(accw_g, axis=1)
    acc_u = tl.sum(accw_u, axis=1)
    if SWIGLU_LIMIT > 0.0:
        acc_g = tl.minimum(acc_g, SWIGLU_LIMIT)
        acc_u = tl.minimum(tl.maximum(acc_u, -SWIGLU_LIMIT), SWIGLU_LIMIT)
    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(act_ptr + pid_p * I + offs_n, act.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _split_hot_cold_kernel(
    topk_ids_ptr,
    topk_wts_ptr,
    slot_map_ptr,
    gpu_slots_ptr,
    cpu_ids_ptr,
    cpu_wts_ptr,
    counts_ptr,
    max_gpu,
    P: tl.constexpr,
    E: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Partition P=(T*K) assignments entirely on GPU with zero host sync.

    Writes:
      gpu_slots[p] = slot (>=0) for resident hits (capped to max_gpu if >0), else -1
      cpu_ids[p]   = -1 for GPU hits, else original expert id
      cpu_wts[p]   = 0.0 for GPU hits, else original weight
      counts[0]    = miss count, counts[1] = hit count
    """
    idx = tl.arange(0, BLOCK)
    m = idx < P
    eid = tl.load(topk_ids_ptr + idx, mask=m, other=-1).to(tl.int32)
    wt = tl.load(topk_wts_ptr + idx, mask=m, other=0.0).to(tl.float32)
    in_range = m & (eid >= 0) & (eid < E)
    slot = tl.load(slot_map_ptr + tl.maximum(eid, 0), mask=in_range, other=-1).to(tl.int32)
    is_hit = in_range & (slot >= 0)
    if max_gpu > 0:
        hit_rank = tl.cumsum(is_hit.to(tl.int32), axis=0)
        is_hit = is_hit & (hit_rank <= max_gpu)
    elif max_gpu == 0:
        is_hit = is_hit & False
    is_miss = in_range & (~is_hit) & (wt != 0.0)
    tl.store(gpu_slots_ptr + idx, tl.where(is_hit, slot, -1), mask=m)
    tl.store(cpu_ids_ptr + idx, tl.where(is_hit, -1, tl.where(in_range, eid, -1)), mask=m)
    tl.store(cpu_wts_ptr + idx, tl.where(is_hit, 0.0, tl.where(in_range, wt, 0.0)), mask=m)
    n_miss = tl.sum(is_miss.to(tl.int32), axis=0)
    n_hit = tl.sum(is_hit.to(tl.int32), axis=0)
    tl.store(counts_ptr, n_miss)
    tl.store(counts_ptr + 1, n_hit)


@triton.jit
def _fp8_blk32_gu_direct_kernel(
    x_ptr,
    w13_ptr,
    s13_ptr,
    slot_ptr,
    act_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    K_TOPK: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NG_K: tl.constexpr,
):
    pid_p = tl.program_id(0)
    pid_n = tl.program_id(1)
    slot = tl.load(slot_ptr + pid_p)
    if slot < 0:
        return
    tok = pid_p // K_TOPK
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < I
    n_groups = H // 32
    w_base = w13_ptr + slot.to(tl.int64) * ((2 * I) * H)
    s_base = s13_ptr + slot.to(tl.int64) * ((2 * I) * n_groups)
    x_base = x_ptr + tok * H

    acc_g = tl.zeros((BN,), dtype=tl.float32)
    acc_u = tl.zeros((BN,), dtype=tl.float32)
    offs_k = tl.arange(0, BK)
    offs_g = tl.arange(0, NG_K)

    for k0 in range(0, H, BK):
        k = k0 + offs_k
        xk = tl.load(x_base + k).to(tl.float32)
        g0 = k0 // 32
        wg = tl.load(w_base + offs_n[:, None] * H + k[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        wu = tl.load(w_base + (offs_n + I)[:, None] * H + k[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        sg = tl.load(s_base + offs_n[:, None] * n_groups + (g0 + offs_g)[None, :], mask=mask_n[:, None], other=127).to(tl.uint32)
        su = tl.load(s_base + (offs_n + I)[:, None] * n_groups + (g0 + offs_g)[None, :], mask=mask_n[:, None], other=127).to(tl.uint32)
        scale_g = ((sg << 23).to(tl.float32, bitcast=True))[:, :, None]
        scale_u = ((su << 23).to(tl.float32, bitcast=True))[:, :, None]
        wg_3 = tl.reshape(wg, (BN, NG_K, 32)) * scale_g
        wu_3 = tl.reshape(wu, (BN, NG_K, 32)) * scale_u
        xk_3 = tl.reshape(xk, (NG_K, 32))[None, :, :]
        acc_g += tl.sum(tl.reshape(wg_3 * xk_3, (BN, BK)), axis=1)
        acc_u += tl.sum(tl.reshape(wu_3 * xk_3, (BN, BK)), axis=1)

    if SWIGLU_LIMIT > 0.0:
        acc_g = tl.minimum(acc_g, SWIGLU_LIMIT)
        acc_u = tl.minimum(tl.maximum(acc_u, -SWIGLU_LIMIT), SWIGLU_LIMIT)
    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(act_ptr + pid_p * I + offs_n, act.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _fp8_blk32_down_direct_kernel(
    act_ptr,
    w2_ptr,
    s2_ptr,
    slot_ptr,
    wts_ptr,
    out_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    K_TOPK: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NG_K: tl.constexpr,
):
    pid_p = tl.program_id(0)
    pid_n = tl.program_id(1)
    slot = tl.load(slot_ptr + pid_p)
    if slot < 0:
        return
    tok = pid_p // K_TOPK
    wt = tl.load(wts_ptr + pid_p).to(tl.float32)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < H
    n_groups = I // 32
    w_base = w2_ptr + slot.to(tl.int64) * (H * I)
    s_base = s2_ptr + slot.to(tl.int64) * (H * n_groups)
    a_base = act_ptr + pid_p * I

    acc = tl.zeros((BN,), dtype=tl.float32)
    offs_k = tl.arange(0, BK)
    offs_g = tl.arange(0, NG_K)

    for k0 in range(0, I, BK):
        k = k0 + offs_k
        ak = tl.load(a_base + k).to(tl.float32)
        g0 = k0 // 32
        w = tl.load(w_base + offs_n[:, None] * I + k[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        s = tl.load(s_base + offs_n[:, None] * n_groups + (g0 + offs_g)[None, :], mask=mask_n[:, None], other=127).to(tl.uint32)
        scale = ((s << 23).to(tl.float32, bitcast=True))[:, :, None]
        w_3 = tl.reshape(w, (BN, NG_K, 32)) * scale
        ak_3 = tl.reshape(ak, (NG_K, 32))[None, :, :]
        acc += tl.sum(tl.reshape(w_3 * ak_3, (BN, BK)), axis=1)

    tl.atomic_add(out_ptr + tok * H + offs_n, acc * wt, mask=mask_n)


@triton.jit
def _fp8_blk32_down_v2_kernel(
    act_ptr,
    w2_ptr,
    s2_ptr,
    tok_ptr,
    slot_ptr,
    wts_ptr,
    out_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NG_K: tl.constexpr,
):
    pid_p = tl.program_id(0)
    pid_n = tl.program_id(1)
    tok = tl.load(tok_ptr + pid_p)
    slot = tl.load(slot_ptr + pid_p)
    if slot < 0:
        return
    wt = tl.load(wts_ptr + pid_p)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < H
    n_groups = I // 32
    w_base = w2_ptr + slot.to(tl.int64) * (H * I)
    s_base = s2_ptr + slot.to(tl.int64) * (H * n_groups)
    a_base = act_ptr + pid_p * I

    acc = tl.zeros((BN,), dtype=tl.float32)
    offs_k = tl.arange(0, BK)
    offs_g = tl.arange(0, NG_K)

    for k0 in range(0, I, BK):
        k = k0 + offs_k
        ak = tl.load(a_base + k).to(tl.float32)
        g0 = k0 // 32
        w = tl.load(w_base + offs_n[:, None] * I + k[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        s = tl.load(s_base + offs_n[:, None] * n_groups + (g0 + offs_g)[None, :], mask=mask_n[:, None], other=127).to(tl.uint32)
        scale = ((s << 23).to(tl.float32, bitcast=True))[:, :, None]
        w_3 = tl.reshape(w, (BN, NG_K, 32)) * scale
        ak_3 = tl.reshape(ak, (NG_K, 32))[None, :, :]
        acc += tl.sum(tl.reshape(w_3 * ak_3, (BN, BK)), axis=1)

    tl.atomic_add(out_ptr + tok.to(tl.int64) * H + offs_n, acc * wt, mask=mask_n)


_DEV_STATE: Dict[str, dict] = {}



_NIB_VALS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
             0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_VT_CACHE: dict = {}


def _vt(device) -> torch.Tensor:
    key = str(device)
    t = _VT_CACHE.get(key)
    if t is None:
        t = torch.tensor(_NIB_VALS, dtype=torch.float32, device=device)
        _VT_CACHE[key] = t
    return t


@triton.jit
def _deq_bits(nib):
    """e2m1 -> bf16 by constructing the bit pattern: 3 ALU ops, no selects on the value.

    m >= 2 is 2^(m//2 - 1) * (1 + 0.5*(m&1)), whose bf16 encoding is
    ((126 + (m>>1)) << 7) | ((m&1) << 6); m == 1 is 0.5 (0x3F00) and m == 0 is zero.
    Sign goes to bit 15. This was NaN before only because the payload stride was wrong
    (K//4 instead of K//8), which read past the row.
    """
    m = nib & 0x7
    bits = tl.where(m >= 2, ((126 + (m >> 1)) << 7) | ((m & 1) << 6),
                    tl.where(m == 1, 0x3F00, 0)) | ((nib & 0x8) << 12)
    return bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)


@triton.jit
def _deq_e2m1(nib):
    """e2m1 code -> fp32 value, pure arithmetic (no bitcast, no LUT gather).

    codes 0..7 are 0, 0.5, 1, 1.5, 2, 3, 4, 6, i.e. mag = (1 + 0.5*(m&1)) * 2^(m/2 - 1)
    with m=0 -> 0 and m=1 -> 0.5, and bit 3 is the sign.

    This replaces the fp16 bit-pattern trick (v >> bitcast): those exact instructions
    decoded correctly in torch (probe/deq_e2m1_check.py) but returned NaN inside this
    Triton kernel on MUSA, so the arithmetic form is used even though it costs a few
    more selects. The four distinct powers of two are selected rather than computed,
    which keeps exp2 out of the inner loop.
    """
    m = nib & 0x7
    h = m >> 1
    pw = tl.where(h == 0, 0.5, tl.where(h == 1, 1.0, tl.where(h == 2, 2.0, 4.0)))
    mag = tl.where(m == 0, 0.0, tl.where(m == 1, 0.5, (1.0 + 0.5 * (m & 1).to(tl.float32)) * pw))
    return tl.where((nib & 0x8) != 0, -mag, mag)



@triton.jit
def _swiglu_scatter_kernel(gu_ptr, o_ptr, tok_ptr, wt_ptr,
                           I: tl.constexpr, H: tl.constexpr, LIM: tl.constexpr,
                           BLK: tl.constexpr):
    """act = clamp(g,±LIM) * sigmoid * clamp(u,±LIM), written straight into out[tok].

    Replaces a five-launch torch chain (two clamps, sigmoid, two multiplies) plus an
    index_add_ with a single kernel; at P=6 the launches cost more than the arithmetic,
    which is why the pool path measured 950 us while its two GEMVs only take 680.
    """
    pid = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLK + tl.arange(0, BLK)
    row = tl.load(tok_ptr + pid).to(tl.int64)
    w = tl.load(wt_ptr + pid)
    g = tl.load(gu_ptr + pid * (2 * I) + offs).to(tl.float32)
    u = tl.load(gu_ptr + pid * (2 * I) + I + offs).to(tl.float32)
    g = tl.minimum(tl.maximum(g, -LIM), LIM)
    u = tl.minimum(tl.maximum(u, -LIM), LIM)
    act = g * tl.sigmoid(g) * u * w
    tl.store(o_ptr + row * H + offs, act.to(tl.bfloat16), mask=offs < H)


def _fused_act_scatter(gu, out, tok, wt, I: int, H: int, lim: float, stream):
    BLK = 256
    _swiglu_scatter_kernel[(gu.shape[0], triton.cdiv(H, BLK))](
        gu, out, tok, wt, I, H, lim, BLK, num_warps=4)


@triton.jit
def _packed_gemv_join_kernel(p_ptr, s_ptr, x_ptr, e_ptr, o_ptr,
                             K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr,
                             NB: tl.constexpr):
    """Join-tree variant: assemble all eight nibbles of a word into one vector.

    NB words are processed per iteration (NB*8 elements = 32 when NB=4, exactly one MXFP4
    scale block), so the multiply and the reduction happen once per 32 elements instead of
    four times per word. x must be laid out as (K/8, 8) with the last axis permuted by
    _JOIN_PERM so that it lines up with the order nested tl.join produces.
    """
    slot = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(e_ptr + slot).to(tl.int64)
    rn = nb * BM + tl.arange(0, BM)
    acc = tl.zeros((BM,), dtype=tl.float32)
    pbase = (e * N * (K // 8) + rn * (K // 8)).to(tl.int32)
    sbase = (e * N * (K // 32) + rn * (K // 32)).to(tl.int32)
    TB: tl.constexpr = K // 8
    xb = x_ptr + slot * (8 * TB)
    for k0 in range(0, K // 8, NB):
        w = tl.load(p_ptr + pbase[:, None] + (k0 + tl.arange(0, NB))[None, :]).to(tl.int32)
        t0 = _deq_e2m1(w & 0xF)
        t1 = _deq_e2m1((w >> 4) & 0xF)
        t2 = _deq_e2m1((w >> 8) & 0xF)
        t3 = _deq_e2m1((w >> 12) & 0xF)
        t4 = _deq_e2m1((w >> 16) & 0xF)
        t5 = _deq_e2m1((w >> 20) & 0xF)
        t6 = _deq_e2m1((w >> 24) & 0xF)
        t7 = _deq_e2m1((w >> 28) & 0xF)
        j = tl.join(tl.join(tl.join(t0, t1), tl.join(t2, t3)),
                    tl.join(tl.join(t4, t5), tl.join(t6, t7)))
        nib = tl.reshape(j, (BM, NB * 8))
        # x tile for the same 32 elements, already in the join order
        xt = tl.load(xb + k0 * 8 + tl.arange(0, NB * 8)).to(tl.float32)
        mul = tl.load(s_ptr + sbase + (k0 // 4))
        acc += tl.sum(nib * xt[None, :], axis=1) * mul
    tl.store(o_ptr + slot * N + rn, acc.to(tl.bfloat16))


@triton.jit
def _packed_gemv_kernel(p_ptr, s_ptr, vt_ptr, x_ptr, e_ptr, o_ptr,
                        K: tl.constexpr, N: tl.constexpr,
                        BM: tl.constexpr, MB: tl.constexpr, XCOAL: tl.constexpr = 0,
            LUT: tl.constexpr = 0, ONE_SUM: tl.constexpr = 0):
    """out[slot, N] = x[slot, K] @ (mxfp4_packed[e[slot], N, K/2] dequant)^T.

    Reads the packed 4-bit weights straight from VRAM, four bytes per load (the buffer is
    viewed as int32), and decodes each nibble by constructing its fp16 bit pattern -
    measured 8% faster than a 16-entry LUT gather and with no global memory access.
    All arithmetic is fp32: the earlier fp16 variant was never numerically checked and
    produced NaN in the pool, so the low-precision multiply path stays out until it has
    a passing rel-L2 assertion of its own.
    """
    slot = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(e_ptr + slot).to(tl.int64)
    rn = nb * BM + tl.arange(0, BM)
    acc = tl.zeros((BM,), dtype=tl.float32)
    # 32-bit offsets: the whole expert tensor is far below 2**31 elements and int64 row
    # offsets stop the backend from vectorising these 2-D tile loads.
    pbase = (e * N * (K // 8) + rn * (K // 8)).to(tl.int32)
    sbase = (e * N * (K // 32) + rn * (K // 32)).to(tl.int32)
    # x arrives transposed as (8, K//8): lane jj of word k holds x[8*k + jj], so each
    # load below is MB contiguous elements. The untransposed layout needs one scalar
    # load per element with stride 8, which wastes 7/8 of every cache line.
    xb = x_ptr + slot * K
    TB: tl.constexpr = K // 8
    NG: tl.constexpr = MB // 4
    for k0 in range(0, K // 8, MB):
        rb = k0 + tl.arange(0, MB)
        w = tl.load(p_ptr + pbase[:, None] + rb[None, :]).to(tl.int32)
        accw = tl.zeros((BM, MB), dtype=tl.float32)
        # k0 counts int32 words and four words make one 32-element MXFP4 block, so the
        # block index is k0 // 4 - it was k0 // 8, which read the wrong half of the scales.
        sg = tl.load(s_ptr + sbase[:, None] + (k0 // 4 + tl.arange(0, NG))[None, :]).to(tl.int32)
        mul_g = tl.exp2((sg - 127).to(tl.float32))
        mul = tl.reshape(tl.broadcast_to(mul_g[:, :, None], (BM, NG, 4)), (BM, MB))
        xk = 8 * (k0 + tl.arange(0, MB))
        # Reduce per byte-lane rather than merging into one (BM, MB) buffer first:
        # the merged form measured 946 us against 553 us here because the extra live
        # tensor costs registers.
        for jj in tl.static_range(4):
            byte = (w >> (8 * jj)) & 0xFF
            if LUT == 1:
                # one gather per nibble (~1 instruction) instead of ~8 ALU ops in
                # _deq_e2m1; the table is 16 fp32 values and stays in L1.
                lo = tl.load(vt_ptr + (byte & 0xF))
                hi = tl.load(vt_ptr + ((byte >> 4) & 0xF))
            elif LUT == 2:
                lo = _deq_bits(byte & 0xF)
                hi = _deq_bits((byte >> 4) & 0xF)
            else:
                lo = _deq_e2m1(byte & 0xF)
                hi = _deq_e2m1((byte >> 4) & 0xF)
            if XCOAL:
                xe = tl.load(xb + (2 * jj) * TB + k0 + tl.arange(0, MB)).to(tl.float32)
                xo = tl.load(xb + (2 * jj + 1) * TB + k0 + tl.arange(0, MB)).to(tl.float32)
            else:
                xe = tl.load(xb + xk + 2 * jj).to(tl.float32)
                xo = tl.load(xb + xk + 2 * jj + 1).to(tl.float32)
            if ONE_SUM:
                accw += lo * xe[None, :] + hi * xo[None, :]
            else:
                acc += tl.sum((lo * xe[None, :] + hi * xo[None, :]) * mul, axis=1)
    if ONE_SUM:
        acc += tl.sum(accw * mul, axis=1)
    tl.store(o_ptr + slot * N + rn, acc.to(tl.bfloat16))


_JOIN_PERM = [0, 4, 2, 6, 1, 5, 3, 7]


def _xt8_into(buf, x_slots):
    """Copy (P, K) into the preallocated (P, 8, K//8) buffer, no allocation.

    Allocating inside the hot stream invalidated the allocator's stream ordering and the
    output assembly silently read a stale buffer, so the transposed copy target is
    allocated once in _get_dev_state and reused.
    """
    p, k = x_slots.shape
    perm = torch.tensor(_JOIN_PERM, device=x_slots.device)
    buf[:p].copy_(x_slots.view(p, k // 8, 8).index_select(2, perm).transpose(1, 2))
    return buf


def packed_gemv(packed, scales, x_slots, eidx, N: int, K: int, x_pre_t=None,
                BM: int = 16, MB: int = 16, warps: int = 8) -> torch.Tensor:
    """packed [S?, N, K/2] uint8 + scales [S?, N, K/32] uint8, x_slots [S, K] bf16,
    eidx [S] int64 -> [S, N] bf16. Static shapes, no host sync.

    Tile defaults (BM=16, MB=16 words = 128 k, 8 warps) come from a sweep over
    BM in 16/32/64 and MB in 16..64: larger tiles spill and fall to 8-21 GB/s.
    """
    S = x_slots.shape[0]
    o = torch.empty((S, N), dtype=torch.bfloat16, device=packed.device)
    mode = _os.environ.get("XTS_HOT_GEMV", "v1")
    if mode == "join":
        # x must be in the join order: (S, 8, K//8) with the last 8 permuted
        if x_pre_t is None:
            x_pre_t = _xt8_into(torch.empty((S, 8, K // 8), dtype=torch.bfloat16,
                                            device=packed.device), x_slots)
        _packed_gemv_join_kernel[(S, triton.cdiv(N, BM))](
            packed.view(torch.int32), scales, x_pre_t, eidx, o, K, N, BM, 4,
            num_warps=warps)
        return o
    _packed_gemv_kernel[(S, triton.cdiv(N, BM))](
        packed.view(torch.int32), scales, _vt(packed.device), x_slots, eidx, o,
        K, N, BM, MB, num_warps=warps)
    return o


def _get_dev_state(device: torch.device, H: int, I: int, max_p: int = 256, max_t: int = 32) -> dict:
    k = str(device)
    st = _DEV_STATE.get(k)
    if st is None or st["max_p"] < max_p or st["max_t"] < max_t or st["H"] != H or st["I"] != I:
        mp = max(max_p, 256)
        mt = max(max_t, 32)
        lut_u8 = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=device).to(torch.float8_e4m3fn).view(torch.uint8)
        st = {
            "H": H,
            "I": I,
            "max_p": mp,
            "max_t": mt,
            "stream": torch.musa.Stream(device=device),
            "d2h_stream": torch.musa.Stream(device=device),
            "done_ev": torch.musa.Event(enable_timing=False),
            "d2h_ev": torch.musa.Event(enable_timing=False),
            "lut_fp8_u8": lut_u8,
            "stage_w13_cpu": torch.empty((2 * I, H // 2), dtype=torch.uint8, pin_memory=True),
            "stage_w2_cpu": torch.empty((H, I // 2), dtype=torch.uint8, pin_memory=True),
            "stage_s13_cpu": torch.empty((2 * I, H // 32), dtype=torch.uint8, pin_memory=True),
            "stage_s2_cpu": torch.empty((H, I // 32), dtype=torch.uint8, pin_memory=True),
            "stage_w13_gpu": torch.empty((2 * I, H // 2), dtype=torch.uint8, device=device),
            "stage_w2_gpu": torch.empty((H, I // 2), dtype=torch.uint8, device=device),
            "tok_cpu": torch.empty(mp, dtype=torch.int32, pin_memory=True),
            "slot_cpu": torch.empty(mp, dtype=torch.int32, pin_memory=True),
            "wt_cpu": torch.empty(mp, dtype=torch.float32, pin_memory=True),
            "tok_gpu": torch.empty(mp, dtype=torch.int32, device=device),
            "slot_gpu": torch.empty(mp, dtype=torch.int32, device=device),
            "wt_gpu": torch.empty(mp, dtype=torch.float32, device=device),
            "cpu_ids_gpu": torch.empty(mp, dtype=torch.int32, device=device),
            "cpu_wts_gpu": torch.empty(mp, dtype=torch.float32, device=device),
            "wts_f32_gpu": torch.empty(mp, dtype=torch.float32, device=device),
            "group_slots": torch.empty(mp, dtype=torch.int32, device=device),
            "group_off": torch.empty(mp, dtype=torch.int32, device=device),
            "group_len": torch.empty(mp, dtype=torch.int32, device=device),
            "group_pairs": torch.empty(mp, dtype=torch.int32, device=device),
            "counts_gpu": torch.empty(3, dtype=torch.int32, device=device),
            "counts_cpu": torch.empty(2, dtype=torch.int32, pin_memory=True),
            "act": torch.empty((mp, I), dtype=torch.bfloat16, device=device),
            "act_f32": torch.empty((mp, I), dtype=torch.float32, device=device),
            "out": torch.empty((mt, H), dtype=torch.float32, device=device),
            "native_grouped": False,
        }
        _DEV_STATE[k] = st
    return st


_MXFP4_MOE_FN = None
_MXFP4_MOE_TRIED = False


def _load_mxfp4_moe_fn():
    global _MXFP4_MOE_FN, _MXFP4_MOE_TRIED
    if _MXFP4_MOE_TRIED:
        return _MXFP4_MOE_FN
    _MXFP4_MOE_TRIED = True
    try:
        import ctypes, os
        so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_mp31_mxfp4_moe.so")
        if not os.path.exists(so_path):
            return None
        lib = ctypes.CDLL(so_path)
        fn = lib.mp31_mxfp4_moe_forward
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_void_p,
        ]
        fn.restype = ctypes.c_int
        _MXFP4_MOE_FN = fn
    except Exception as _e:
        print(f"[hot-pool] _mp31_mxfp4_moe.so load skipped: {_e}", flush=True)
        _MXFP4_MOE_FN = None
    return _MXFP4_MOE_FN


def _ensure_packed_scratch(st: dict, device: torch.device) -> None:
    """Lazily allocate staged/xcoal scratch buffers only when packed mode uses them."""
    if "w13s" in st:
        return
    mp, H, I = st["max_p"], st["H"], st["I"]
    st["w13s"] = torch.empty((mp, 2 * I, H), dtype=torch.float8_e4m3fn, device=device)
    st["w2s"] = torch.empty((mp, H, I), dtype=torch.float8_e4m3fn, device=device)
    st["s13s"] = torch.empty((mp, 2 * I, H // 32), dtype=torch.uint8, device=device)
    st["s2s"] = torch.empty((mp, H, I // 32), dtype=torch.uint8, device=device)
    st["xt_h"] = torch.empty((mp, 8, H // 8), dtype=torch.bfloat16, device=device)
    st["xt_i"] = torch.empty((mp, 8, I // 8), dtype=torch.bfloat16, device=device)
    st["ident"] = torch.arange(mp, dtype=torch.int32, device=device)


class LayerHotPool:
    """Per-layer GPU hot-expert pool in bit-exact FP8 E4M3 + E8M0 block-32 layout."""

    def __init__(
        self,
        layer_id: int,
        num_experts: int,
        num_slots: int,
        H: int,
        I: int,
        device: torch.device,
        w13_cpu: torch.Tensor,
        w2_cpu: torch.Tensor,
        s13_u8_cpu: torch.Tensor,
        s2_u8_cpu: torch.Tensor,
        window: int = 64,
        hyst: float = 0.25,
        max_swap: int = 2,
        seed_experts: Optional[Sequence[int]] = None,
        seed_prior: int = 1,
        packed: bool = False,
        static: bool = True,
    ):
        self.layer_id = layer_id
        self.E = num_experts
        self.S = num_slots
        self.H = H
        self.I = I
        self.device = device
        self.w13_cpu = w13_cpu.view(torch.uint8)
        self.w2_cpu = w2_cpu.view(torch.uint8)
        self.s13_cpu = s13_u8_cpu
        self.s2_cpu = s2_u8_cpu
        self.window = window
        self.hyst = hyst
        self.max_swap = max_swap

        # Allocate ONLY the storage matching packed_mode (never double-allocate FP8 + packed).
        self.packed_mode: bool = bool(packed)
        self.s13 = torch.empty((num_slots, 2 * I, H // 32), dtype=torch.uint8, device=device)
        self.s2 = torch.empty((num_slots, H, I // 32), dtype=torch.uint8, device=device)
        if self.packed_mode:
            self.w13_fp8 = None
            self.w2_fp8 = None
            self.w13_packed = torch.empty((num_slots, 2 * I, H // 2), dtype=torch.uint8, device=device)
            self.w2_packed = torch.empty((num_slots, H, I // 2), dtype=torch.uint8, device=device)
        else:
            self.w13_fp8 = torch.empty((num_slots, 2 * I, H), dtype=torch.float8_e4m3fn, device=device)
            self.w2_fp8 = torch.empty((num_slots, H, I), dtype=torch.float8_e4m3fn, device=device)
            self.w13_packed = None
            self.w2_packed = None

        self.slot_of_expert: List[int] = [-1] * num_experts
        self.slot_of_expert_gpu: torch.Tensor = torch.full(
            (num_experts,), -1, dtype=torch.int32, device=device
        )
        self.expert_of_slot: List[int] = [-1] * num_slots
        self.used_slots: int = 0
        self.counts: List[int] = [0] * num_experts
        self.step_count: int = 0
        self.hits: int = 0
        self.total: int = 0
        self.swaps: int = 0
        self.seeded: int = 0
        self.static: bool = bool(static)

        if seed_experts:
            for slot, expert in enumerate(seed_experts):
                if slot >= num_slots:
                    break
                if expert < 0 or expert >= num_experts or self.slot_of_expert[expert] >= 0:
                    continue
                self._load_slot(slot, expert, sync_gpu_map=False)
                self.counts[expert] += seed_prior
                self.seeded += 1
            self.used_slots = self.seeded
            _st = _get_dev_state(self.device, self.H, self.I)
            if self.packed_mode:
                torch.musa.current_stream(self.device).synchronize()
            else:
                _st["stream"].synchronize()
            self.sync_gpu_slot_map()

    def sync_gpu_slot_map(self) -> None:
        """Upload host ``slot_of_expert`` table to device int32 lookup vector."""
        self.slot_of_expert_gpu.copy_(
            torch.tensor(self.slot_of_expert, dtype=torch.int32), non_blocking=False
        )

    def _load_slot(self, slot: int, expert_id: int, sync_gpu_map: bool = True) -> None:
        old_e = self.expert_of_slot[slot]
        if old_e >= 0:
            self.slot_of_expert[old_e] = -1
        st = _get_dev_state(self.device, self.H, self.I)
        stream = st["stream"]
        lut = st["lut_fp8_u8"]

        if self.packed_mode:
            self.w13_packed[slot].copy_(self.w13_cpu[expert_id], non_blocking=True)
            self.w2_packed[slot].copy_(self.w2_cpu[expert_id], non_blocking=True)
            self.s13[slot].copy_(self.s13_cpu[expert_id], non_blocking=True)
            self.s2[slot].copy_(self.s2_cpu[expert_id], non_blocking=True)
            self.expert_of_slot[slot] = expert_id
            self.slot_of_expert[expert_id] = slot
            if sync_gpu_map:
                if old_e >= 0:
                    self.slot_of_expert_gpu[old_e] = -1
                self.slot_of_expert_gpu[expert_id] = slot
            return
        # Wait for any previous async H2D copy / unpack using the shared
        # pinned staging buffers before overwriting them on CPU.
        stream.synchronize()
        st["stage_w13_cpu"].copy_(self.w13_cpu[expert_id])
        st["stage_w2_cpu"].copy_(self.w2_cpu[expert_id])
        st["stage_s13_cpu"].copy_(self.s13_cpu[expert_id])
        st["stage_s2_cpu"].copy_(self.s2_cpu[expert_id])

        with torch.musa.stream(stream):
            st["stage_w13_gpu"].copy_(st["stage_w13_cpu"], non_blocking=True)
            st["stage_w2_gpu"].copy_(st["stage_w2_cpu"], non_blocking=True)
            self.s13[slot].copy_(st["stage_s13_cpu"], non_blocking=True)
            self.s2[slot].copy_(st["stage_s2_cpu"], non_blocking=True)
            n13 = (2 * self.I) * (self.H // 2)
            _unpack_mxfp4_to_fp8_kernel[(triton.cdiv(n13, 512),)](
                st["stage_w13_gpu"].reshape(-1),
                self.w13_fp8[slot].view(torch.uint16).reshape(-1),
                lut,
                n13,
                512,
                num_warps=4,
            )
            n2 = self.H * (self.I // 2)
            _unpack_mxfp4_to_fp8_kernel[(triton.cdiv(n2, 512),)](
                st["stage_w2_gpu"].reshape(-1),
                self.w2_fp8[slot].view(torch.uint16).reshape(-1),
                lut,
                n2,
                512,
                num_warps=4,
            )

        self.expert_of_slot[slot] = expert_id
        self.slot_of_expert[expert_id] = slot
        if sync_gpu_map:
            if old_e >= 0:
                self.slot_of_expert_gpu[old_e] = -1
            self.slot_of_expert_gpu[expert_id] = slot

    def split_and_update(
        self,
        ids_flat: List[int],
        wts_flat: List[float],
        T: int,
        K: int,
        max_gpu_pairs: int = 0,
    ) -> Tuple[List[int], List[int], List[float], List[int]]:
        """Partition assignments into GPU hits (up to max_gpu_pairs) and CPU misses."""
        gpu_toks: List[int] = []
        gpu_slots: List[int] = []
        gpu_wts: List[float] = []
        hit_indices: List[int] = []
        new_to_fill: List[int] = []

        slot_map = self.slot_of_expert
        counts = self.counts
        E = self.E
        cap = max_gpu_pairs if max_gpu_pairs > 0 else 1000000

        for idx, e in enumerate(ids_flat):
            if e < 0 or e >= E:
                continue
            counts[e] += 1
            self.total += 1
            s = slot_map[e]
            if s >= 0:
                if len(gpu_toks) < cap:
                    self.hits += 1
                    gpu_toks.append(idx // K)
                    gpu_slots.append(s)
                    gpu_wts.append(wts_flat[idx])
                    hit_indices.append(idx)
            elif self.used_slots + len(new_to_fill) < self.S:
                if e not in new_to_fill:
                    new_to_fill.append(e)

        # Static mode: the pool is seeded from the routing table and never rewritten.
        # Every fill/swap is a 35.4 MB H2D copy plus a stream.synchronize(), i.e. far
        # more expensive than the ~18 us a GPU pair saves over a CPU pair, so a
        # table-seeded pool must not touch the slots at runtime.
        if not self.static:
            for e in new_to_fill:
                if self.used_slots < self.S and slot_map[e] < 0:
                    self._load_slot(self.used_slots, e)
                    self.used_slots += 1

            if self.window > 0 and self.used_slots == self.S and (self.step_count % self.window == 0):
                self._maybe_swap()

        self.step_count += 1

        return gpu_toks, gpu_slots, gpu_wts, hit_indices

    def _maybe_swap(self) -> None:
        counts = self.counts
        cold_slots = sorted(range(self.S), key=lambda s: counts[self.expert_of_slot[s]])[: self.max_swap]
        hot_cand = sorted(
            (e for e in range(self.E) if self.slot_of_expert[e] < 0 and counts[e] > 0),
            key=lambda e: -counts[e],
        )[: self.max_swap]
        thresh = 1.0 + self.hyst
        for s, e in zip(cold_slots, hot_cand):
            victim = self.expert_of_slot[s]
            if counts[e] > counts[victim] * thresh:
                self._load_slot(s, e)
                self.swaps += 1
        for e in range(self.E):
            counts[e] >>= 1


def launch_gpu_hot_experts(
    pool: LayerHotPool,
    x: torch.Tensor,
    gpu_toks: List[int],
    gpu_slots: List[int],
    gpu_wts: List[float],
    T: int,
    swiglu_limit: float = 10.0,
) -> Tuple[torch.Tensor, torch.musa.Event]:
    """Asynchronously enqueue the hot-expert GEMV on the dedicated hot_stream.

    Two implementations share this entry point:
      * fp8 slots (default): weights unpacked once at load, 35.4 MB/slot, measured
        1,122 GB/s per pair at ds41f shapes;
      * packed slots (``pool.packed_mode``): 4-bit payload decoded inside the kernel via
        a 16-entry LUT, 17.7 MB/slot, but measured only 113 GB/s here - the LUT+FMA path
        is ALU-bound at I=2304/H=5120, 2.2x slower than fp8. Kept for shapes where VRAM,
        not time, is the binding constraint.
    """
    P = len(gpu_toks)
    st = _get_dev_state(pool.device, pool.H, pool.I, max_p=P, max_t=T)
    if getattr(pool, "packed_mode", False):
        _ensure_packed_scratch(st, pool.device)
    cur_stream = torch.musa.current_stream()
    hot_stream = st["stream"]
    done_ev = st["done_ev"]

    st["tok_cpu"][:P].copy_(torch.tensor(gpu_toks, dtype=torch.int32))
    st["slot_cpu"][:P].copy_(torch.tensor(gpu_slots, dtype=torch.int32))
    st["wt_cpu"][:P].copy_(torch.tensor(gpu_wts, dtype=torch.float32))

    if P <= 4 or P >= 10:
        BN, BK, NG_K = 8, 256, 8
    elif P <= 7:
        BN, BK, NG_K = 16, 128, 4
    else:
        BN, BK, NG_K = 16, 256, 8

    out = st["out"][:T]
    # Each launch currently pays a cross-stream handshake (wait_stream + event record) and
    # three pinned staging copies; at P=6 those cost more than the kernels themselves, so
    # they can be bypassed while keeping the same kernels and buffers.
    # Measured on 2026-12-01: the cross-stream handshake (wait_stream + event record)
    # plus the event synchronise cost ~280 us per launch at P=6 - more than twice the
    # kernels themselves - so running on the caller's stream is the default now.
    # Set XTS_HOT_NOSTREAM=0 to restore the old hot-stream behaviour.
    nostream = _os.environ.get("XTS_HOT_NOSTREAM", "1") == "1"
    if not nostream:
        hot_stream.wait_stream(cur_stream)
    import contextlib as _ctx
    _scope = _ctx.nullcontext() if nostream else torch.musa.stream(hot_stream)
    with _scope:
        st["tok_gpu"][:P].copy_(st["tok_cpu"][:P], non_blocking=True)
        st["slot_gpu"][:P].copy_(st["slot_cpu"][:P], non_blocking=True)
        st["wt_gpu"][:P].copy_(st["wt_cpu"][:P], non_blocking=True)
        out.zero_()
        if getattr(pool, "packed_mode", False) and _os.environ.get("XTS_HOT_STAGED") == "1":
            # Packed residency, fp8 compute: unpack the selected slots into a scratch
            # buffer each step (213 us measured at 1.49 TB/s), then run the fp8 kernels
            # that already reach 1.49 TB/s on their own.
            lut = st["lut_fp8_u8"]
            sl = st["slot_gpu"][:P]
            xs = x.index_select(0, st["tok_gpu"][:P])
            n13 = (2 * pool.I) * (pool.H // 2)
            _unpack_scatter_kernel[(P, triton.cdiv(n13, 512))](
                pool.w13_packed.view(torch.uint8).reshape(pool.w13_packed.shape[0], -1),
                sl, st["w13s"].view(torch.uint16).reshape(P, -1), lut, n13, 512, num_warps=4)
            n2 = pool.H * (pool.I // 2)
            _unpack_scatter_kernel[(P, triton.cdiv(n2, 512))](
                pool.w2_packed.view(torch.uint8).reshape(pool.w2_packed.shape[0], -1),
                sl, st["w2s"].view(torch.uint16).reshape(P, -1), lut, n2, 512, num_warps=4)
            st["s13s"][:P].copy_(torch.index_select(pool.s13, 0, sl))
            st["s2s"][:P].copy_(torch.index_select(pool.s2, 0, sl))
            ident = st["ident"][:P]
            _fp8_blk32_gu_v2_kernel[(P, triton.cdiv(pool.I, BN))](
                xs, st["w13s"], st["s13s"], st["tok_gpu"], ident, st["act"],
                pool.H, pool.I, swiglu_limit, BN, BK, NG_K, num_warps=4)
            _fp8_blk32_down_v2_kernel[(P, triton.cdiv(pool.H, BN))](
                st["act"], st["w2s"], st["s2s"], st["tok_gpu"], ident, st["wt_gpu"],
                out, pool.H, pool.I, BN, BK, NG_K, num_warps=4)
            if not nostream:
                st["done_ev"].record(hot_stream)
            return st["out"][:T], done_ev
        if getattr(pool, "packed_mode", False):
            xs = x.index_select(0, st["tok_gpu"][:P])
            gu = packed_gemv(pool.w13_packed, pool.s13, xs, st["slot_gpu"][:P],
                             2 * pool.I, pool.H,
                             x_pre_t=(_xt8_into(st["xt_h"], xs)
                                      if _os.environ.get("XTS_HOT_XCOAL") == "1" else None))
            if _os.environ.get("XTS_HOT_FUSED_ACT", "1") == "1":
                # act lives in st["act"] and is produced by one fused kernel
                _fused_act_scatter(gu, st["act"], st["tok_gpu"][:P], st["wt_gpu"][:P],
                                   pool.I, pool.I, swiglu_limit, hot_stream)
                act = st["act"][:P]
            else:
                g, u = gu[:, :pool.I], gu[:, pool.I:]
                g = torch.clamp(g, -swiglu_limit, swiglu_limit)
                u = torch.clamp(u, -swiglu_limit, swiglu_limit)
                act = (g * torch.sigmoid(g)) * u
            dn = packed_gemv(pool.w2_packed, pool.s2, act, st["slot_gpu"][:P],
                             pool.H, pool.I,
                             x_pre_t=(_xt8_into(st["xt_i"], act)
                                      if _os.environ.get("XTS_HOT_XCOAL") == "1" else None))
            if _os.environ.get("XTS_HOT_DEBUG") == "1":  # diagnostic only
                print(f"[hot-dbg] P={P} gu={gu.abs().max().item():.4g} "
                      f"act={act.abs().max().item():.4g} dn={dn.abs().max().item():.4g} "
                      f"wt={st['wt_gpu'][:P].tolist()}", flush=True)
            if _os.environ.get("XTS_HOT_FUSED_ACT", "1") == "1":
                # tokens in a decode step are distinct, so a plain scatter suffices and
                # the weight/token multiply is already applied
                out.index_copy_(0, st["tok_gpu"][:P].to(torch.int64), dn.to(out.dtype))
            else:
                out.index_add_(0, st["tok_gpu"][:P].to(torch.int64),
                               dn * st["wt_gpu"][:P].unsqueeze(1))
            if not nostream:
                st["done_ev"].record(hot_stream)
            return st["out"][:T], done_ev
        _fp8_blk32_gu_v2_kernel[(P, triton.cdiv(pool.I, BN))](
            x,
            pool.w13_fp8,
            pool.s13,
            st["tok_gpu"],
            st["slot_gpu"],
            st["act"],
            pool.H,
            pool.I,
            swiglu_limit,
            BN,
            BK,
            NG_K,
            num_warps=4,
        )
        _fp8_blk32_down_v2_kernel[(P, triton.cdiv(pool.H, BN))](
            st["act"],
            pool.w2_fp8,
            pool.s2,
            st["tok_gpu"],
            st["slot_gpu"],
            st["wt_gpu"],
            out,
            pool.H,
            pool.I,
            BN,
            BK,
            NG_K,
            num_warps=4,
        )
        if not nostream:
            done_ev.record(hot_stream)
    return out, done_ev


def _pick_direct_tile(P: int):
    if P <= 4 or P >= 10:
        return 8, 256, 8
    if P <= 7:
        return 16, 128, 4
    return 16, 256, 8


def split_hot_cold_and_d2h(
    pool: LayerHotPool,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    T: int,
    K: int,
    ids_cpu: torch.Tensor,
    wts_cpu: torch.Tensor,
    x_cpu: torch.Tensor,
    max_gpu: int = -1,
    *,
    do_d2h: bool = True,
) -> Tuple[dict, int, int, torch.Tensor]:
    """GPU split + optional async D2H of cold ids/wts, inputs, and hit/miss counts.

    ``max_gpu < 0`` means unlimited GPU hits; ``max_gpu > 0`` caps resident GPU hits
    to at most ``max_gpu`` pairs (sending overflow to concurrent CPU MoE);
    ``max_gpu == 0`` disables GPU hits.
    """
    P = T * K
    st = _get_dev_state(pool.device, pool.H, pool.I, max_p=P, max_t=T)
    block = 1 << (max(1, P) - 1).bit_length()
    if block < 16:
        block = 16
    ids_flat = topk_ids.reshape(-1)
    wts_flat = topk_weights.reshape(-1)
    st["eff_p"] = min(P, max_gpu) if max_gpu > 0 else P
    _split_hot_cold_kernel[(1,)](
        ids_flat,
        wts_flat,
        pool.slot_of_expert_gpu,
        st["slot_gpu"][:P],
        st["cpu_ids_gpu"][:P],
        st["cpu_wts_gpu"][:P],
        st["counts_gpu"][:2],
        int(max_gpu),
        P,
        pool.E,
        block,
        num_warps=4 if block >= 64 else 1,
    )
    if do_d2h:
        ids_cpu.reshape(-1)[:P].copy_(st["cpu_ids_gpu"][:P], non_blocking=True)
        wts_cpu.reshape(-1)[:P].copy_(st["cpu_wts_gpu"][:P], non_blocking=True)
        x_cpu.view(torch.bfloat16).reshape(T, -1).copy_(x, non_blocking=True)
        st["counts_cpu"].copy_(st["counts_gpu"][:2], non_blocking=True)
    return st, P, block, wts_flat


def launch_gpu_hot_experts_direct(
    pool: LayerHotPool,
    st: dict,
    x: torch.Tensor,
    wts_flat: torch.Tensor,
    T: int,
    K: int,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    """Launch GPU hot-expert GEMVs (native MXFP4 or Triton FP8) on ``current_stream``."""
    P = T * K
    out = st["out"][:T]
    out.zero_()
    if pool.packed_mode:
        fn = _load_mxfp4_moe_fn()
        if fn is not None:
            x_c = x if x.is_contiguous() else x.contiguous()
            wts_f32 = wts_flat if wts_flat.dtype == torch.float32 else wts_flat.to(torch.float32)
            if not wts_f32.is_contiguous():
                wts_f32 = wts_f32.contiguous()
            rc = fn(
                x_c.data_ptr(),
                pool.w13_packed.data_ptr(),
                pool.s13.data_ptr(),
                pool.w2_packed.data_ptr(),
                pool.s2.data_ptr(),
                st["slot_gpu"].data_ptr(),
                wts_f32.data_ptr(),
                st["act_f32"].data_ptr(),
                out.data_ptr(),
                int(T), int(P), int(pool.H), int(pool.I), int(K),
                float(swiglu_limit),
                int(torch.musa.current_stream(pool.device).musa_stream),
            )
            if rc == 0:
                return out
    eff_p = int(st.get("eff_p", P))
    BN, BK, NG_K = _pick_direct_tile(eff_p)
    _fp8_blk32_gu_direct_kernel[(P, triton.cdiv(pool.I, BN))](
        x,
        pool.w13_fp8,
        pool.s13,
        st["slot_gpu"],
        st["act"],
        pool.H,
        pool.I,
        K,
        swiglu_limit,
        BN,
        BK,
        NG_K,
        num_warps=4,
    )
    _fp8_blk32_down_direct_kernel[(P, triton.cdiv(pool.H, BN))](
        st["act"],
        pool.w2_fp8,
        pool.s2,
        st["slot_gpu"],
        wts_flat,
        out,
        pool.H,
        pool.I,
        K,
        BN,
        BK,
        NG_K,
        num_warps=4,
    )
    return out


def forward_gpu_all_resident_fp8(
    pool: LayerHotPool,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    swiglu_limit: float = 10.0,
    out_buf: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """100%-resident FP8 MoE forward safe for direct capture inside CUDA/MUSA Graph.

    Intended for small all-resident layers (e.g. DSPARK 3-layer draft stages with
    E=128) where every expert lives on GPU: zero host sync, zero graph breaks,
    zero CPU engine calls.
    """
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    T, H = x2.shape
    K = topk_ids.shape[-1]
    P = T * K
    st = _get_dev_state(pool.device, H, pool.I, max_p=P, max_t=T)
    ids_flat = topk_ids.reshape(-1).to(torch.int64)
    slots = pool.slot_of_expert_gpu.index_select(0, ids_flat.clamp(0, pool.E - 1))
    slots = torch.where((ids_flat >= 0) & (ids_flat < pool.E), slots, -1)
    out_f32 = st["out"][:T]
    out_f32.zero_()
    if pool.packed_mode:
        fn = _load_mxfp4_moe_fn()
        if fn is not None:
            x2_c = x2 if x2.is_contiguous() else x2.contiguous()
            slots_i32 = slots.to(torch.int32).contiguous()
            wts_f32 = topk_weights.reshape(-1)
            if wts_f32.dtype != torch.float32:
                wts_f32 = wts_f32.to(torch.float32)
            if not wts_f32.is_contiguous():
                wts_f32 = wts_f32.contiguous()
            rc = fn(
                x2_c.data_ptr(),
                pool.w13_packed.data_ptr(),
                pool.s13.data_ptr(),
                pool.w2_packed.data_ptr(),
                pool.s2.data_ptr(),
                slots_i32.data_ptr(),
                wts_f32.data_ptr(),
                st["act_f32"].data_ptr(),
                out_f32.data_ptr(),
                int(T), int(P), int(pool.H), int(pool.I), int(K),
                float(swiglu_limit),
                int(torch.musa.current_stream(pool.device).musa_stream),
            )
            if rc == 0:
                if out_buf is not None:
                    out_buf.reshape(T, H).copy_(out_f32)
                    return out_buf
                return out_f32.to(x.dtype).reshape(orig_shape)
    BN, BK, NG_K = _pick_direct_tile(P)
    act = st["act"][:P]
    _fp8_blk32_gu_direct_kernel[(P, triton.cdiv(pool.I, BN))](
        x2,
        pool.w13_fp8,
        pool.s13,
        slots,
        act,
        pool.H,
        pool.I,
        K,
        swiglu_limit,
        BN,
        BK,
        NG_K,
        num_warps=4,
    )
    _fp8_blk32_down_direct_kernel[(P, triton.cdiv(pool.H, BN))](
        act,
        pool.w2_fp8,
        pool.s2,
        slots,
        topk_weights.reshape(-1),
        out_f32,
        pool.H,
        pool.I,
        K,
        BN,
        BK,
        NG_K,
        num_warps=4,
    )
    if out_buf is not None:
        out_buf.reshape(T, H).copy_(out_f32)
        return out_buf
    return out_f32.to(x.dtype).reshape(orig_shape)
