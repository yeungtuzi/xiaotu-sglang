"""ds41f 解码用的稀疏 MLA Triton 内核（**每 token 交错**的 584B KV 布局）。

与 vLLM 的可移植内核唯一的区别：
- 每个 token 的字节排布是 [448B fp8 nope][128B bf16 rope][8B ue8m0 scale]，步长 584；
- 因此 scale 地址 = token 基址 + 576，而不是 block 末尾的 scale 区。

其余（在线 softmax、slot→(block,pos) 寻址、`-1` 跳过）与已验证版本一致。
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

try:
    from sglang.srt.layers.moe import musa_prefill_opt as _xts_mpo

    _xts_mpo.install()
except Exception:
    pass


@triton.jit
def _e4m3_to_f32(x):
    """fp8 e4m3 位 → f32（与 vLLM 的 _e4m3_uint8_to_f32 等价）。"""
    u = x.to(tl.uint32)
    sign = (u >> 7) & 1
    expo = (u >> 3) & 0xF
    mant = u & 0x7
    normal = (1.0 + mant.to(tl.float32) / 8.0) * tl.exp2(expo.to(tl.float32) - 7.0)
    subnormal = mant.to(tl.float32) / 8.0 * tl.exp2(-6.0)
    val = tl.where(expo == 0, subnormal, normal)
    return tl.where(sign == 1, -val, val)


@triton.jit
def _interleaved_decode_kernel(
    q_ptr,
    k_cache_ptr,
    slot_ids_ptr,
    lens_ptr,
    max_score_ptr,
    denom_ptr,
    acc_ptr,
    stride_q_t: tl.constexpr,
    stride_q_h: tl.constexpr,
    stride_q_d: tl.constexpr,
    stride_slot_t: tl.constexpr,
    stride_slot_c: tl.constexpr,
    stride_state_t: tl.constexpr,
    stride_state_h: tl.constexpr,
    stride_acc_t: tl.constexpr,
    stride_acc_h: tl.constexpr,
    stride_acc_d: tl.constexpr,
    cache_block_size: tl.constexpr,
    token_stride: tl.constexpr,
    block_stride: tl.constexpr,
    fp8_dim: tl.constexpr,
    scale_off: tl.constexpr,
    quant_block: tl.constexpr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    num_candidates,
    candidate_offset,
    scale: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    token_idx = tl.program_id(0)
    head_block_idx = tl.program_id(1)
    head_offsets = head_block_idx * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    dim_offsets = tl.arange(0, BLOCK_D)
    head_mask = head_offsets < num_heads
    dim_mask = dim_offsets < head_dim
    matrix_mask = head_mask[:, None] & dim_mask[None, :]

    q = tl.load(
        q_ptr
        + token_idx * stride_q_t
        + head_offsets[:, None] * stride_q_h
        + dim_offsets[None, :] * stride_q_d,
        mask=matrix_mask,
        other=0.0,
    ).to(tl.float32)

    state_offsets = token_idx * stride_state_t + head_offsets * stride_state_h
    acc_offsets = (
        token_idx * stride_acc_t
        + head_offsets[:, None] * stride_acc_h
        + dim_offsets[None, :] * stride_acc_d
    )
    running_max = tl.load(max_score_ptr + state_offsets, mask=head_mask, other=-float("inf"))
    running_denom = tl.load(denom_ptr + state_offsets, mask=head_mask, other=0.0)
    running_acc = tl.load(acc_ptr + acc_offsets, mask=matrix_mask, other=0.0).to(tl.float32)

    valid_len = tl.load(lens_ptr + token_idx)
    local_eff = tl.minimum(num_candidates, tl.maximum(valid_len - candidate_offset, 0))

    fp8_mask = dim_offsets < fp8_dim
    rope_mask = (dim_offsets >= fp8_dim) & dim_mask
    rope_offsets = tl.maximum(dim_offsets - fp8_dim, 0)

    for candidate_idx in range(0, local_eff):
        slot_id = tl.load(
            slot_ids_ptr
            + token_idx * stride_slot_t
            + (candidate_offset + candidate_idx) * stride_slot_c
        )
        if slot_id >= 0:
            block_idx = slot_id // cache_block_size
            pos_in_block = slot_id % cache_block_size
            base = (
                k_cache_ptr
                + block_idx.to(tl.int64) * block_stride
                + pos_in_block.to(tl.int64) * token_stride
            )
            x_uint8 = tl.load(base + dim_offsets, mask=fp8_mask, other=0)
            x_float = _e4m3_to_f32(x_uint8)
            scale_offsets = dim_offsets // quant_block
            encoded = tl.load(base + scale_off + scale_offsets, mask=fp8_mask, other=127)
            x_dequant = x_float * tl.exp2(encoded.to(tl.float32) - 127.0)
            rope_ptr = (base + fp8_dim).to(tl.pointer_type(tl.bfloat16))
            rope = tl.load(rope_ptr + rope_offsets, mask=rope_mask, other=0.0).to(tl.float32)
            kv = tl.where(fp8_mask, x_dequant, rope)
            kv = tl.where(dim_mask, kv, 0.0)

            score = tl.sum(q * kv[None, :], axis=1) * scale
            next_max = tl.maximum(running_max, score)
            prev_weight = tl.exp(running_max - next_max)
            cand_weight = tl.exp(score - next_max)
            running_acc = (
                running_acc * prev_weight[:, None] + kv[None, :] * cand_weight[:, None]
            )
            running_denom = running_denom * prev_weight + cand_weight
            running_max = next_max

    tl.store(max_score_ptr + state_offsets, running_max, mask=head_mask)
    tl.store(denom_ptr + state_offsets, running_denom, mask=head_mask)
    tl.store(acc_ptr + acc_offsets, running_acc, mask=matrix_mask)


@triton.jit
def _block_decode_kernel(
    q_ptr,
    k_cache_ptr,
    slot_ids_ptr,
    lens_ptr,
    max_score_ptr,
    denom_ptr,
    acc_ptr,
    stride_q_t: tl.constexpr,
    stride_q_h: tl.constexpr,
    stride_q_d: tl.constexpr,
    stride_slot_t: tl.constexpr,
    stride_slot_c: tl.constexpr,
    stride_state_t: tl.constexpr,
    stride_state_h: tl.constexpr,
    stride_acc_t: tl.constexpr,
    stride_acc_h: tl.constexpr,
    stride_acc_d: tl.constexpr,
    cache_block_size: tl.constexpr,
    block_stride: tl.constexpr,
    fp8_dim: tl.constexpr,
    quant_block: tl.constexpr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    num_candidates,
    candidate_offset,
    scale: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Authoritative v4 block KV layout decoder:
    per-page: [token 0..P-1 nope(448B)+rope(128B) = P*576B][token 0..P-1 scale = P*8B].
    """
    token_idx = tl.program_id(0)
    head_block_idx = tl.program_id(1)
    head_offsets = head_block_idx * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    dim_offsets = tl.arange(0, BLOCK_D)
    head_mask = head_offsets < num_heads
    dim_mask = dim_offsets < head_dim
    matrix_mask = head_mask[:, None] & dim_mask[None, :]

    q = tl.load(
        q_ptr
        + token_idx * stride_q_t
        + head_offsets[:, None] * stride_q_h
        + dim_offsets[None, :] * stride_q_d,
        mask=matrix_mask,
        other=0.0,
    ).to(tl.float32)

    state_offsets = token_idx * stride_state_t + head_offsets * stride_state_h
    acc_offsets = (
        token_idx * stride_acc_t
        + head_offsets[:, None] * stride_acc_h
        + dim_offsets[None, :] * stride_acc_d
    )
    running_max = tl.load(max_score_ptr + state_offsets, mask=head_mask, other=-float("inf"))
    running_denom = tl.load(denom_ptr + state_offsets, mask=head_mask, other=0.0)
    running_acc = tl.load(acc_ptr + acc_offsets, mask=matrix_mask, other=0.0).to(tl.float32)

    valid_len = tl.load(lens_ptr + token_idx)
    local_eff = tl.minimum(num_candidates, tl.maximum(valid_len - candidate_offset, 0))

    fp8_mask = dim_offsets < fp8_dim
    rope_mask = (dim_offsets >= fp8_dim) & dim_mask
    rope_offsets = tl.maximum(dim_offsets - fp8_dim, 0)
    scale_offsets = dim_offsets // quant_block
    page_data_bytes: tl.constexpr = cache_block_size * 576

    for candidate_idx in range(0, local_eff):
        slot_id = tl.load(
            slot_ids_ptr
            + token_idx * stride_slot_t
            + (candidate_offset + candidate_idx) * stride_slot_c
        )
        if slot_id >= 0:
            block_idx = slot_id // cache_block_size
            pos_in_block = slot_id % cache_block_size
            block_base = k_cache_ptr + block_idx.to(tl.int64) * block_stride
            data_base = block_base + pos_in_block.to(tl.int64) * 576
            scale_base = block_base + page_data_bytes + pos_in_block.to(tl.int64) * 8

            x_uint8 = tl.load(data_base + dim_offsets, mask=fp8_mask, other=0)
            x_float = _e4m3_to_f32(x_uint8)
            encoded = tl.load(scale_base + scale_offsets, mask=fp8_mask, other=127)
            x_dequant = x_float * ((encoded.to(tl.uint32) << 23).to(tl.float32, bitcast=True))
            rope_ptr = (data_base + fp8_dim).to(tl.pointer_type(tl.bfloat16))
            rope = tl.load(rope_ptr + rope_offsets, mask=rope_mask, other=0.0).to(tl.float32)
            kv = tl.where(fp8_mask, x_dequant, rope)
            kv = tl.where(dim_mask, kv, 0.0)

            score = tl.sum(q * kv[None, :], axis=1) * scale
            next_max = tl.maximum(running_max, score)
            prev_weight = tl.exp(running_max - next_max)
            cand_weight = tl.exp(score - next_max)
            running_acc = (
                running_acc * prev_weight[:, None] + kv[None, :] * cand_weight[:, None]
            )
            running_denom = running_denom * prev_weight + cand_weight
            running_max = next_max

    tl.store(max_score_ptr + state_offsets, running_max, mask=head_mask)
    tl.store(denom_ptr + state_offsets, running_denom, mask=head_mask)
    tl.store(acc_ptr + acc_offsets, running_acc, mask=matrix_mask)


@triton.jit
def _block_decode_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    slot_ids_ptr,
    lens_ptr,
    p_max_ptr,
    p_den_ptr,
    p_acc_ptr,
    stride_q_t: tl.constexpr,
    stride_q_h: tl.constexpr,
    stride_q_d: tl.constexpr,
    stride_slot_t: tl.constexpr,
    stride_slot_c: tl.constexpr,
    cache_block_size: tl.constexpr,
    block_stride: tl.constexpr,
    fp8_dim: tl.constexpr,
    quant_block: tl.constexpr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    num_candidates,
    candidate_offset,
    scale: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    token_idx = tl.program_id(0)
    head_block_idx = tl.program_id(1)
    split_idx = tl.program_id(2)

    valid_len = tl.load(lens_ptr + token_idx)
    local_eff = tl.minimum(num_candidates, tl.maximum(valid_len - candidate_offset, 0))
    chunk = (local_eff + SPLIT_K - 1) // SPLIT_K
    c_start = split_idx * chunk
    c_end = tl.minimum(c_start + chunk, local_eff)

    head_offsets = head_block_idx * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    dim_offsets = tl.arange(0, BLOCK_D)
    head_mask = head_offsets < num_heads
    dim_mask = dim_offsets < head_dim
    matrix_mask = head_mask[:, None] & dim_mask[None, :]

    st_base = (token_idx * SPLIT_K + split_idx) * num_heads + head_offsets
    acc_base = ((token_idx * SPLIT_K + split_idx) * num_heads + head_offsets[:, None]) * head_dim + dim_offsets[None, :]

    if c_start >= c_end:
        tl.store(p_max_ptr + st_base, tl.full((HEAD_BLOCK,), -float("inf"), dtype=tl.float32), mask=head_mask)
        tl.store(p_den_ptr + st_base, tl.zeros((HEAD_BLOCK,), dtype=tl.float32), mask=head_mask)
        tl.store(p_acc_ptr + acc_base, tl.zeros((HEAD_BLOCK, BLOCK_D), dtype=tl.float32), mask=matrix_mask)
        return

    q = tl.load(
        q_ptr
        + token_idx * stride_q_t
        + head_offsets[:, None] * stride_q_h
        + dim_offsets[None, :] * stride_q_d,
        mask=matrix_mask,
        other=0.0,
    ).to(tl.float32)

    running_max = tl.full((HEAD_BLOCK,), -float("inf"), dtype=tl.float32)
    running_denom = tl.zeros((HEAD_BLOCK,), dtype=tl.float32)
    running_acc = tl.zeros((HEAD_BLOCK, BLOCK_D), dtype=tl.float32)

    fp8_mask = dim_offsets < fp8_dim
    rope_mask = (dim_offsets >= fp8_dim) & dim_mask
    rope_offsets = tl.maximum(dim_offsets - fp8_dim, 0)
    scale_offsets = dim_offsets // quant_block
    page_data_bytes: tl.constexpr = cache_block_size * 576

    for candidate_idx in range(c_start, c_end):
        slot_id = tl.load(
            slot_ids_ptr
            + token_idx * stride_slot_t
            + (candidate_offset + candidate_idx) * stride_slot_c
        )
        if slot_id >= 0:
            block_idx = slot_id // cache_block_size
            pos_in_block = slot_id % cache_block_size
            block_base = k_cache_ptr + block_idx.to(tl.int64) * block_stride
            data_base = block_base + pos_in_block.to(tl.int64) * 576
            scale_base = block_base + page_data_bytes + pos_in_block.to(tl.int64) * 8

            x_uint8 = tl.load(data_base + dim_offsets, mask=fp8_mask, other=0)
            x_float = _e4m3_to_f32(x_uint8)
            encoded = tl.load(scale_base + scale_offsets, mask=fp8_mask, other=127)
            x_dequant = x_float * ((encoded.to(tl.uint32) << 23).to(tl.float32, bitcast=True))
            rope_ptr = (data_base + fp8_dim).to(tl.pointer_type(tl.bfloat16))
            rope = tl.load(rope_ptr + rope_offsets, mask=rope_mask, other=0.0).to(tl.float32)
            kv = tl.where(fp8_mask, x_dequant, rope)
            kv = tl.where(dim_mask, kv, 0.0)

            score = tl.sum(q * kv[None, :], axis=1) * scale
            next_max = tl.maximum(running_max, score)
            prev_weight = tl.exp(running_max - next_max)
            cand_weight = tl.exp(score - next_max)
            running_acc = (
                running_acc * prev_weight[:, None] + kv[None, :] * cand_weight[:, None]
            )
            running_denom = running_denom * prev_weight + cand_weight
            running_max = next_max

    tl.store(p_max_ptr + st_base, running_max, mask=head_mask)
    tl.store(p_den_ptr + st_base, running_denom, mask=head_mask)
    tl.store(p_acc_ptr + acc_base, running_acc, mask=matrix_mask)


@triton.jit
def _merge_splitk_kernel(
    p_max_ptr,
    p_den_ptr,
    p_acc_ptr,
    max_ptr,
    den_ptr,
    acc_ptr,
    stride_state_t: tl.constexpr,
    stride_state_h: tl.constexpr,
    stride_acc_t: tl.constexpr,
    stride_acc_h: tl.constexpr,
    stride_acc_d: tl.constexpr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    dmask = d < head_dim
    st_off = t * stride_state_t + h * stride_state_h
    acc_off = t * stride_acc_t + h * stride_acc_h + d * stride_acc_d

    g_max = tl.load(max_ptr + st_off)
    g_den = tl.load(den_ptr + st_off)
    g_acc = tl.load(acc_ptr + acc_off, mask=dmask, other=0.0)

    for s in range(0, SPLIT_K):
        p_st = (t * SPLIT_K + s) * num_heads + h
        p_ac = ((t * SPLIT_K + s) * num_heads + h) * head_dim + d
        sm = tl.load(p_max_ptr + p_st)
        sd = tl.load(p_den_ptr + p_st)
        if sd > 0.0:
            sa = tl.load(p_acc_ptr + p_ac, mask=dmask, other=0.0)
            nm = tl.maximum(g_max, sm)
            pw = tl.exp(g_max - nm)
            sw = tl.exp(sm - nm)
            g_acc = g_acc * pw + sa * sw
            g_den = g_den * pw + sd * sw
            g_max = nm

    tl.store(max_ptr + st_off, g_max)
    tl.store(den_ptr + st_off, g_den)
    tl.store(acc_ptr + acc_off, g_acc, mask=dmask)


_SPLITK_BUFS = {}


def _get_splitk_bufs(T: int, SK: int, H: int, D: int, device: torch.device):
    key = (T, SK, H, D, str(device))
    b = _SPLITK_BUFS.get(key)
    if b is None:
        b = (
            torch.empty((T, SK, H), dtype=torch.float32, device=device),
            torch.empty((T, SK, H), dtype=torch.float32, device=device),
            torch.empty((T, SK, H, D), dtype=torch.float32, device=device),
        )
        _SPLITK_BUFS[key] = b
    return b


def accumulate_interleaved_decode(
    q: torch.Tensor,          # [T, H, 512] bf16
    k_cache: torch.Tensor,    # uint8 [num_blocks, bytes_per_page] (block) or [num_blocks, P, 1, 584] (interleaved)
    slot_ids: torch.Tensor,   # [T, C] int32（-1 表示无效）
    lens: torch.Tensor,       # [T] int32
    page_size: int,
    scale: float,
    max_score: torch.Tensor,
    denom: torch.Tensor,
    acc: torch.Tensor,
    candidate_offset: int = 0,
    head_block_size: int = 4,
) -> None:
    import os as _os
    T, H, D = q.shape
    fp8_dim = 448
    scale_off = fp8_dim + 2 * (D - fp8_dim)   # 448 + 128 = 576
    block_stride = int(k_cache.stride(0))
    use_block = (
        _os.environ.get("QFNMX_STORE_LAYOUT", "block") == "block"
        or k_cache.ndim == 2
        or int(k_cache.stride(1)) < 576
    )
    if use_block:
        # Derive effective page_size from bytes_per_page so both main (256) and c128 extra (16) caches work!
        bytes_per_page = int(k_cache.shape[-1]) if k_cache.ndim == 2 else block_stride
        eff_page = page_size
        if bytes_per_page < page_size * 584:
            eff_page = max(1, bytes_per_page // 584)
        hb = max(head_block_size, 4)
        C = int(slot_ids.shape[1])
        # Use Split-K for small-T decode (6x-27x faster than serial candidate loop!)
        if T <= 8 and C >= 32 and _os.environ.get("XTS_DECODE_MLA_SPLITK", "1") == "1":
            sk = 16 if C >= 256 else 8
            pm, pd, pa = _get_splitk_bufs(T, sk, H, D, q.device)
            b_d = min(1024, triton.next_power_of_2(D))
            _block_decode_splitk_kernel[(T, triton.cdiv(H, hb), sk)](
                q,
                k_cache,
                slot_ids,
                lens,
                pm,
                pd,
                pa,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                slot_ids.stride(0),
                slot_ids.stride(1),
                eff_page,
                block_stride,
                fp8_dim,
                64,
                H,
                D,
                C,
                candidate_offset,
                scale,
                SPLIT_K=sk,
                HEAD_BLOCK=hb,
                BLOCK_D=b_d,
                num_warps=4,
            )
            _merge_splitk_kernel[(T, H)](
                pm,
                pd,
                pa,
                max_score,
                denom,
                acc,
                max_score.stride(0),
                max_score.stride(1),
                acc.stride(0),
                acc.stride(1),
                acc.stride(2),
                H,
                D,
                SPLIT_K=sk,
                BLOCK_D=b_d,
                num_warps=4,
            )
            return
        grid = (T, triton.cdiv(H, hb))
        _block_decode_kernel[grid](
            q,
            k_cache,
            slot_ids,
            lens,
            max_score,
            denom,
            acc,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            slot_ids.stride(0),
            slot_ids.stride(1),
            max_score.stride(0),
            max_score.stride(1),
            acc.stride(0),
            acc.stride(1),
            acc.stride(2),
            eff_page,
            block_stride,
            fp8_dim,
            64,
            H,
            D,
            slot_ids.shape[1],
            candidate_offset,
            scale,
            HEAD_BLOCK=hb,
            BLOCK_D=min(1024, triton.next_power_of_2(D)),
            num_warps=4,
        )
        return
    token_stride = int(k_cache.stride(1))
    grid = (T, triton.cdiv(H, head_block_size))
    _interleaved_decode_kernel[grid](
        q,
        k_cache,
        slot_ids,
        lens,
        max_score,
        denom,
        acc,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        slot_ids.stride(0),
        slot_ids.stride(1),
        max_score.stride(0),
        max_score.stride(1),
        acc.stride(0),
        acc.stride(1),
        acc.stride(2),
        page_size,
        token_stride,
        block_stride,
        fp8_dim,
        scale_off,
        64,
        H,
        D,
        slot_ids.shape[1],
        candidate_offset,
        scale,
        HEAD_BLOCK=head_block_size,
        BLOCK_D=min(1024, triton.next_power_of_2(D)),
        num_warps=8,
    )
