"""SM80 (NVIDIA A100) Triton kernels for DeepSeek-V4/V4.1 sparse MLA & FP8 KV layout.

Why this module exists:
- Triton 3.7.1 on SM80 rejects the ``float8_e4m3fn`` (``fp8e4nv``) IR type.
- ``sgl_kernel.flash_mla`` is SM90/SM100-only for sparse MLA decode/prefill.
- Here all KV storage/loads of FP8 nope data use raw ``tl.uint8`` with bit-exact
  E4M3FN <-> FP32 bit manipulation, and MQA attention groups heads across
  Tensor Cores (``tl.dot``) with split-KV parallelism for A100 HBM saturation.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple, Union

import torch
import triton
import triton.language as tl

_LOG2E = tl.constexpr(1.4426950408889634)
_DIM_NOPE = 448
_DIM_ROPE = 64
_DIM_TOTAL = _DIM_NOPE + _DIM_ROPE  # 512
_TILE_SIZE = 64
_NUM_SCALE_TILES = _DIM_NOPE // _TILE_SIZE  # 7
_NOPE_ROPE_BYTES = _DIM_NOPE + _DIM_ROPE * 2  # 576
_PADDED_SCALE_PER_TOKEN = _NUM_SCALE_TILES + 1  # 8


# ---------------------------------------------------------------------------
# Bit-exact E4M3FN & UE8M0 helpers (SM80-safe, no fp8e4nv IR type)
# ---------------------------------------------------------------------------


@triton.jit
def _e4m3fn_u8_to_f32(b):
    """Decode E4M3FN byte(s) stored in uint8 to float32."""
    b_i = b.to(tl.int32)
    sign = (b_i >> 7) & 1
    exp = (b_i >> 3) & 0xF
    man = b_i & 0x7
    is_nan = (exp == 15) & (man == 7)
    norm_bits = (sign << 31) | ((exp + 120) << 23) | (man << 20)
    norm_f32 = norm_bits.to(tl.float32, bitcast=True)
    sub_f32 = man.to(tl.float32) * 0.001953125  # 2^-9
    sub_f32 = tl.where(sign != 0, -sub_f32, sub_f32)
    zero_f32 = (sign << 31).to(tl.float32, bitcast=True)
    sub_or_zero = tl.where(man == 0, zero_f32, sub_f32)
    nan_f32 = tl.full([], 0x7FC00000, dtype=tl.int32).to(tl.float32, bitcast=True)
    return tl.where(exp == 0, sub_or_zero, tl.where(is_nan, nan_f32, norm_f32))


@triton.jit
def _f32_to_e4m3fn_u8(x):
    """Round float32 to IEEE E4M3FN byte (round-to-nearest-even, clamp to +-448)."""
    u = x.to(tl.float32).to(tl.int32, bitcast=True)
    sign_bit = tl.where(u < 0, 0x80, 0)
    abs_u = u & 0x7FFFFFFF
    abs_x = abs_u.to(tl.float32, bitcast=True)
    # 16384.0 = 2^14 has ULP = 2^-9, letting FP32 addition round subnormals cleanly
    sub_byte = (abs_x + 16384.0).to(tl.int32, bitcast=True) - 0x46800000
    exp_norm = (abs_u >> 23) - 120
    man = (abs_u >> 20) & 7
    rem = abs_u & 0xFFFFF
    round_up = tl.where(
        (rem > 0x80000) | ((rem == 0x80000) & ((man & 1) != 0)), 1, 0
    )
    norm_byte = (exp_norm << 3) + man + round_up
    mag_byte = tl.where(
        abs_u > 0x7F800000,
        0x7F,
        tl.where(
            abs_u >= 0x43E00000,
            0x7E,
            tl.where(abs_u < 0x3C800000, sub_byte, norm_byte),
        ),
    )
    return (sign_bit | mag_byte).to(tl.uint8)


@triton.jit
def _ue8m0_to_f32(u):
    """Decode UE8M0 byte to float32 (byte 0 -> 2^-127, 255 -> NaN, else 2^(u-127))."""
    u_i = u.to(tl.int32)
    normal = (u_i << 23).to(tl.float32, bitcast=True)
    denorm = tl.full([], 0x00400000, dtype=tl.int32).to(tl.float32, bitcast=True)
    nan_v = tl.full([], 0x7FC00000, dtype=tl.int32).to(tl.float32, bitcast=True)
    return tl.where(u_i == 255, nan_v, tl.where(u_i == 0, denorm, normal))


# ---------------------------------------------------------------------------
# 1. Quantize K (BF16 [T, 512]) -> NopeFp8RopeBf16Pack (SM80 uint8 kernel)
# ---------------------------------------------------------------------------


@triton.jit
def _quant_k_cache_sm80_kernel(
    k_bf16_ptr,
    k_nope_u8_ptr,
    k_rope_bf16_ptr,
    scale_u8_ptr,
    k_bf16_stride_0,
    k_nope_stride_0,
    k_rope_stride_0,
    scale_stride_0,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    NUM_TILES: tl.constexpr,
    EPS: tl.constexpr,
):
    token_id = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1)
    offs = tl.arange(0, TILE_SIZE)

    if tile_id == NUM_TILES:
        rope_mask = offs < DIM_ROPE
        rope_data = tl.load(
            k_bf16_ptr + token_id * k_bf16_stride_0 + DIM_NOPE + offs,
            mask=rope_mask,
            other=0.0,
        )
        tl.store(
            k_rope_bf16_ptr + token_id * k_rope_stride_0 + offs,
            rope_data,
            mask=rope_mask,
        )
    else:
        x_f32 = tl.load(
            k_bf16_ptr + token_id * k_bf16_stride_0 + tile_id * TILE_SIZE + offs
        ).to(tl.float32)
        max_abs = tl.maximum(tl.max(tl.abs(x_f32)), EPS)
        ceil_log2 = tl.math.ceil(tl.log2(max_abs / 448.0))
        scale_pow2 = tl.exp2(ceil_log2)
        x_scaled = tl.clamp(x_f32 / scale_pow2, -448.0, 448.0)
        u8 = _f32_to_e4m3fn_u8(x_scaled)
        tl.store(
            k_nope_u8_ptr + token_id * k_nope_stride_0 + tile_id * TILE_SIZE + offs,
            u8,
        )
        exponent = ceil_log2.to(tl.int32)
        scale_byte = tl.maximum(tl.minimum(exponent + 127, 254), 0).to(tl.uint8)
        tl.store(scale_u8_ptr + token_id * scale_stride_0 + tile_id, scale_byte)


def quant_to_nope_fp8_rope_bf16_pack_sm80(k_bf16: torch.Tensor):
    """SM80 drop-in replacement for quant_to_nope_fp8_rope_bf16_pack_triton."""
    from sglang.kernels.ops.attention.dsv4.index_buf_accessor import (
        NopeFp8RopeBf16Pack,
    )

    assert k_bf16.dtype == torch.bfloat16
    num_tokens, hidden_dim = k_bf16.shape
    assert hidden_dim == _DIM_TOTAL
    if not k_bf16.is_contiguous():
        k_bf16 = k_bf16.contiguous()

    k_nope_u8 = torch.empty(
        (num_tokens, _DIM_NOPE), dtype=torch.uint8, device=k_bf16.device
    )
    k_rope_bf16 = torch.empty(
        (num_tokens, _DIM_ROPE), dtype=torch.bfloat16, device=k_bf16.device
    )
    scale_u8 = torch.empty(
        (num_tokens, _NUM_SCALE_TILES), dtype=torch.uint8, device=k_bf16.device
    )
    if num_tokens > 0:
        _quant_k_cache_sm80_kernel[(num_tokens, _NUM_SCALE_TILES + 1)](
            k_bf16,
            k_nope_u8,
            k_rope_bf16,
            scale_u8,
            k_bf16.stride(0),
            k_nope_u8.stride(0),
            k_rope_bf16.stride(0),
            scale_u8.stride(0),
            DIM_NOPE=_DIM_NOPE,
            DIM_ROPE=_DIM_ROPE,
            TILE_SIZE=_TILE_SIZE,
            NUM_TILES=_NUM_SCALE_TILES,
            EPS=1e-8,
        )
    return NopeFp8RopeBf16Pack(
        k_nope_fp8=k_nope_u8.view(torch.float8_e4m3fn),
        k_rope_bf16=k_rope_bf16,
        scale_k_nope_ue8m0=scale_u8,
    )


# ---------------------------------------------------------------------------
# 2. Paged KV cache write (SetKAndS for DSv4 and DSA without fp8e4nv in Triton)
# ---------------------------------------------------------------------------


@triton.jit
def _set_k_and_s_dsv4_sm80_kernel(
    buf_u8_ptr,
    buf_bf16_ptr,
    loc_ptr,
    k_nope_u8_ptr,
    k_rope_ptr,
    scale_u8_ptr,
    k_nope_stride_0,
    k_rope_stride_0,
    scale_stride_0,
    PAGE_SIZE: tl.constexpr,
    BUF_NUMEL_PER_PAGE: tl.constexpr,
    NUM_NOPE_ELEMS_PER_TOKEN: tl.constexpr,
    NUM_ROPE_ELEMS_PER_TOKEN: tl.constexpr,
    NUM_NOPE_ROPE_BYTES_PER_TOKEN: tl.constexpr,
    NUM_SCALE_ELEMS_PER_TOKEN: tl.constexpr,
    PADDED_SCALE_ELEMS_PER_TOKEN: tl.constexpr,
    S_OFFSET_NBYTES_IN_PAGE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
    BLOCK_SCALE: tl.constexpr,
):
    token_id = tl.program_id(0).to(tl.int64)
    loc = tl.load(loc_ptr + token_id).to(tl.int64)

    nope_range = tl.arange(0, BLOCK_NOPE)
    nope_mask = nope_range < NUM_NOPE_ELEMS_PER_TOKEN
    k_nope = tl.load(
        k_nope_u8_ptr + token_id * k_nope_stride_0 + nope_range,
        mask=nope_mask,
        other=0,
    )

    rope_range = tl.arange(0, BLOCK_ROPE)
    k_rope = tl.load(k_rope_ptr + token_id * k_rope_stride_0 + rope_range)

    scale_range = tl.arange(0, BLOCK_SCALE)
    scale_mask = scale_range < NUM_SCALE_ELEMS_PER_TOKEN
    k_scale = tl.load(
        scale_u8_ptr + token_id * scale_stride_0 + scale_range,
        mask=scale_mask,
        other=0,
    )

    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE

    out_nope_offs = (
        page_idx * BUF_NUMEL_PER_PAGE
        + in_page * NUM_NOPE_ROPE_BYTES_PER_TOKEN
        + nope_range
    )
    out_rope_offs = (
        page_idx * (BUF_NUMEL_PER_PAGE // 2)
        + in_page * (NUM_NOPE_ROPE_BYTES_PER_TOKEN // 2)
        + (NUM_NOPE_ELEMS_PER_TOKEN // 2)
        + rope_range
    )
    out_scale_offs = (
        page_idx * BUF_NUMEL_PER_PAGE
        + S_OFFSET_NBYTES_IN_PAGE
        + in_page * PADDED_SCALE_ELEMS_PER_TOKEN
        + scale_range
    )

    tl.store(buf_u8_ptr + out_nope_offs, k_nope, mask=nope_mask)
    tl.store(buf_bf16_ptr + out_rope_offs, k_rope)
    tl.store(buf_u8_ptr + out_scale_offs, k_scale, mask=scale_mask)


def set_k_and_s_dsv4_sm80(
    buf: torch.Tensor,
    loc: torch.Tensor,
    nope_fp8_rope_bf16_pack,
    page_size: int,
) -> None:
    """SM80 replacement for dsv4.index_buf_accessor._set_k_and_s_triton."""
    num_tokens = loc.shape[0]
    if num_tokens == 0:
        return
    num_pages, buf_numel_per_page = buf.shape
    k_nope_u8 = nope_fp8_rope_bf16_pack.k_nope_fp8.view(torch.uint8)
    k_rope = nope_fp8_rope_bf16_pack.k_rope_bf16
    scale = nope_fp8_rope_bf16_pack.scale_k_nope_ue8m0
    assert buf.dtype == torch.uint8 and buf.is_contiguous()
    assert k_nope_u8.is_contiguous() and k_rope.is_contiguous() and scale.is_contiguous()
    nope_dim = k_nope_u8.shape[1]
    rope_dim = k_rope.shape[1]
    scale_dim = scale.shape[1]
    nope_rope_bytes = nope_dim + rope_dim * 2
    _set_k_and_s_dsv4_sm80_kernel[(num_tokens,)](
        buf,
        buf.view(torch.bfloat16),
        loc,
        k_nope_u8,
        k_rope,
        scale,
        k_nope_u8.stride(0),
        k_rope.stride(0),
        scale.stride(0),
        PAGE_SIZE=page_size,
        BUF_NUMEL_PER_PAGE=buf_numel_per_page,
        NUM_NOPE_ELEMS_PER_TOKEN=nope_dim,
        NUM_ROPE_ELEMS_PER_TOKEN=rope_dim,
        NUM_NOPE_ROPE_BYTES_PER_TOKEN=nope_rope_bytes,
        NUM_SCALE_ELEMS_PER_TOKEN=scale_dim,
        PADDED_SCALE_ELEMS_PER_TOKEN=scale_dim + 1,
        S_OFFSET_NBYTES_IN_PAGE=page_size * nope_rope_bytes,
        BLOCK_NOPE=512,
        BLOCK_ROPE=64,
        BLOCK_SCALE=8,
    )


@triton.jit
def _set_k_and_s_dsa_sm80_kernel(
    buf_u8_ptr,
    buf_f32_ptr,
    loc_ptr,
    k_u8_ptr,
    scale_f32_ptr,
    k_stride_0,
    PAGE_SIZE: tl.constexpr,
    BUF_NUMEL_PER_PAGE: tl.constexpr,
    NUM_K_ELEMS: tl.constexpr,
    S_OFFSET_NBYTES_IN_PAGE: tl.constexpr,
):
    token_id = tl.program_id(0).to(tl.int64)
    loc = tl.load(loc_ptr + token_id).to(tl.int64)
    offs = tl.arange(0, NUM_K_ELEMS)
    k_u8 = tl.load(k_u8_ptr + token_id * k_stride_0 + offs)
    sc = tl.load(scale_f32_ptr + token_id)

    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    out_k = page_idx * BUF_NUMEL_PER_PAGE + in_page * NUM_K_ELEMS + offs
    out_s = (page_idx * BUF_NUMEL_PER_PAGE + S_OFFSET_NBYTES_IN_PAGE) // 4 + in_page
    tl.store(buf_u8_ptr + out_k, k_u8)
    tl.store(buf_f32_ptr + out_s, sc)


def set_k_and_s_dsa_sm80(
    buf: torch.Tensor,
    loc: torch.Tensor,
    index_k: torch.Tensor,
    index_k_scale: torch.Tensor,
    page_size: int,
) -> None:
    """SM80 replacement for dsa.index_buf_accessor._set_k_and_s_triton."""
    num_tokens = loc.shape[0]
    if num_tokens == 0:
        return
    num_pages, buf_numel_per_page = buf.shape
    k_u8 = index_k.view(torch.uint8)
    if index_k_scale.ndim == 2:
        index_k_scale = index_k_scale.squeeze(-1)
    index_k_scale = index_k_scale.contiguous()
    _set_k_and_s_dsa_sm80_kernel[(num_tokens,)](
        buf,
        buf.view(torch.float32),
        loc,
        k_u8,
        index_k_scale,
        k_u8.stride(0),
        PAGE_SIZE=page_size,
        BUF_NUMEL_PER_PAGE=buf_numel_per_page,
        NUM_K_ELEMS=k_u8.shape[1],
        S_OFFSET_NBYTES_IN_PAGE=page_size * k_u8.shape[1],
    )


# ---------------------------------------------------------------------------
# 3. Dequantize paged KV cache (KVLayout.V4 -> [num_tokens, 1, 512] bf16)
# ---------------------------------------------------------------------------


@triton.jit
def _dequantize_k_cache_paged_sm80_kernel(
    output_ptr,
    buf_u8_ptr,
    buf_bf16_ptr,
    page_table_ptr,
    output_stride_0,
    BYTES_PER_PAGE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    NUM_SCALE_TILES: tl.constexpr,
    NOPE_ROPE_BYTES: tl.constexpr,
    PADDED_SCALE_PER_TOKEN: tl.constexpr,
    S_OFFSET_BYTES: tl.constexpr,
):
    token_id = tl.program_id(0).to(tl.int64)
    loc = tl.load(page_table_ptr + token_id).to(tl.int64)
    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    page_byte_base = page_idx * BYTES_PER_PAGE
    token_data_base = page_byte_base + in_page * NOPE_ROPE_BYTES
    token_scale_base = (
        page_byte_base + S_OFFSET_BYTES + in_page * PADDED_SCALE_PER_TOKEN
    )
    out_row_base = token_id * output_stride_0

    nope_offs = tl.arange(0, TILE_SIZE)
    for tile_id in tl.static_range(NUM_SCALE_TILES):
        u8_vals = tl.load(buf_u8_ptr + token_data_base + tile_id * TILE_SIZE + nope_offs)
        fp_vals = _e4m3fn_u8_to_f32(u8_vals)
        scale_u8 = tl.load(buf_u8_ptr + token_scale_base + tile_id)
        scale_f32 = _ue8m0_to_f32(scale_u8)
        tl.store(
            output_ptr + out_row_base + tile_id * TILE_SIZE + nope_offs,
            (fp_vals * scale_f32).to(output_ptr.dtype.element_ty),
        )

    rope_offs = tl.arange(0, DIM_ROPE)
    bf16_off = (token_data_base + DIM_NOPE) // 2 + rope_offs
    rope_data = tl.load(buf_bf16_ptr + bf16_off)
    tl.store(output_ptr + out_row_base + DIM_NOPE + rope_offs, rope_data)


def dequantize_k_cache_paged_sm80(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    page_size: int,
    out: Optional[torch.Tensor] = None,
    layout: Union[object, str] = "v4",
) -> torch.Tensor:
    """SM80 drop-in replacement for dsv4.dequant_k_cache.dequantize_k_cache_paged."""
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

    parsed_layout = KVLayout.parse(layout)
    if parsed_layout is not KVLayout.V4:
        from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
            dequantize_k_cache_paged_v41,
        )

        return dequantize_k_cache_paged_v41(
            quant_k_cache,
            page_table_1_flattened,
            page_size,
            out=out,
            layout=parsed_layout,
        )

    assert quant_k_cache.is_contiguous()
    assert page_table_1_flattened.dtype in (torch.int32, torch.int64)
    quant_u8 = quant_k_cache.view(torch.uint8)
    num_tokens = page_table_1_flattened.shape[0]
    bytes_per_page = quant_u8.shape[-1]

    if out is None:
        out = torch.empty(
            (num_tokens, 1, _DIM_TOTAL),
            dtype=torch.bfloat16,
            device=quant_k_cache.device,
        )
    else:
        assert out.shape == (num_tokens, 1, _DIM_TOTAL)
        assert out.dtype == torch.bfloat16

    if num_tokens == 0:
        return out

    buf_u8 = quant_u8.reshape(-1)
    buf_bf16 = quant_u8.view(torch.bfloat16).reshape(-1)
    _dequantize_k_cache_paged_sm80_kernel[(num_tokens,)](
        out,
        buf_u8,
        buf_bf16,
        page_table_1_flattened,
        out.stride(0),
        BYTES_PER_PAGE=bytes_per_page,
        PAGE_SIZE=page_size,
        DIM_NOPE=_DIM_NOPE,
        DIM_ROPE=_DIM_ROPE,
        TILE_SIZE=_TILE_SIZE,
        NUM_SCALE_TILES=_NUM_SCALE_TILES,
        NOPE_ROPE_BYTES=_NOPE_ROPE_BYTES,
        PADDED_SCALE_PER_TOKEN=_PADDED_SCALE_PER_TOKEN,
        S_OFFSET_BYTES=page_size * _NOPE_ROPE_BYTES,
    )
    return out


# ---------------------------------------------------------------------------
# 4. Sparse MLA Decode (head-grouped Tensor-Core split-KV + LSE merge)
# ---------------------------------------------------------------------------


@triton.jit
def _sparse_decode_splitkv_kernel(
    Q_ptr,  # [M, H, 512] bf16
    cache_u8_ptr,  # flat uint8 over raw pages
    cache_bf16_ptr,  # flat bf16 over raw pages
    indices_ptr,  # [M, topk] int32
    topk_len_ptr,  # [M] int32
    PO_ptr,  # [M, total_splits, H, 512] float32
    PL_ptr,  # [M, total_splits, H] float32
    sm_scale: tl.float32,
    page_size: tl.int32,
    page_bytes: tl.int64,
    scale_section_off: tl.int64,
    H: tl.int32,
    topk: tl.int32,
    total_splits: tl.int32,
    split_offset: tl.int32,
    tokens_per_split: tl.int32,
    HAS_TOPK_LEN: tl.constexpr,
    stride_qm: tl.int64,
    stride_qh: tl.int64,
    stride_im: tl.int64,
    stride_pom: tl.int64,
    stride_pos: tl.int64,
    stride_poh: tl.int64,
    stride_plm: tl.int64,
    stride_pls: tl.int64,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Process one (m, head_block, kv_split) tile for paged V4 KV cache."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1)
    pid_hb = tl.program_id(2)

    h_offs = pid_hb * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    # Partition D=512 into 4 exact scale-aligned power-of-2 chunks:
    # c0=[0:256] (tiles 0..3), c1=[256:384] (tiles 4..5), c2=[384:448] (tile 6), c3=[448:512] (rope bf16)
    o256 = tl.arange(0, 256)
    o128 = tl.arange(0, 128)
    o64 = tl.arange(0, 64)

    q_base = pid_m * stride_qm + h_offs[:, None].to(tl.int64) * stride_qh
    q0 = (
        tl.load(Q_ptr + q_base + o256[None, :], mask=h_mask[:, None], other=0.0).to(
            tl.float32
        )
        * sm_scale
    ).to(tl.bfloat16)
    q1 = (
        tl.load(Q_ptr + q_base + 256 + o128[None, :], mask=h_mask[:, None], other=0.0).to(
            tl.float32
        )
        * sm_scale
    ).to(tl.bfloat16)
    q2 = (
        tl.load(Q_ptr + q_base + 384 + o64[None, :], mask=h_mask[:, None], other=0.0).to(
            tl.float32
        )
        * sm_scale
    ).to(tl.bfloat16)
    q3 = (
        tl.load(Q_ptr + q_base + 448 + o64[None, :], mask=h_mask[:, None], other=0.0).to(
            tl.float32
        )
        * sm_scale
    ).to(tl.bfloat16)

    valid_topk = topk
    if HAS_TOPK_LEN:
        valid_topk = tl.minimum(tl.load(topk_len_ptr + pid_m).to(tl.int32), topk)

    kv_start = pid_s * tokens_per_split
    kv_end = tl.minimum(kv_start + tokens_per_split, valid_topk)

    m_i = tl.full([BLOCK_H], -1e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, 256], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)

    g256 = (o256 >> 6).to(tl.int64)  # 0..3
    g128 = (4 + (o128 >> 6)).to(tl.int64)  # 4..5
    t_offs = tl.arange(0, BLOCK_T)

    for t_base in range(kv_start, kv_end, BLOCK_T):
        t_idx = t_base + t_offs
        t_valid = t_idx < kv_end
        raw_idx = tl.load(
            indices_ptr + pid_m * stride_im + t_idx, mask=t_valid, other=-1
        )
        idx_valid = t_valid & (raw_idx >= 0)
        safe_idx = tl.where(idx_valid, raw_idx, 0)

        page_ids = (safe_idx // page_size).to(tl.int64)
        page_pos = (safe_idx % page_size).to(tl.int64)
        tok_data = page_ids * page_bytes + page_pos * 576
        tok_scale = page_ids * page_bytes + scale_section_off + page_pos * 8

        # Gather & dequant chunk 0 [BLOCK_T, 256]
        u0 = tl.load(
            cache_u8_ptr + tok_data[:, None] + o256[None, :],
            mask=idx_valid[:, None],
            other=0,
        )
        s0 = _ue8m0_to_f32(
            tl.load(
                cache_u8_ptr + tok_scale[:, None] + g256[None, :],
                mask=idx_valid[:, None],
                other=127,
            )
        )
        k0 = tl.where(idx_valid[:, None], _e4m3fn_u8_to_f32(u0) * s0, 0.0).to(
            tl.bfloat16
        )

        # Chunk 1 [BLOCK_T, 128]
        u1 = tl.load(
            cache_u8_ptr + tok_data[:, None] + 256 + o128[None, :],
            mask=idx_valid[:, None],
            other=0,
        )
        s1 = _ue8m0_to_f32(
            tl.load(
                cache_u8_ptr + tok_scale[:, None] + g128[None, :],
                mask=idx_valid[:, None],
                other=127,
            )
        )
        k1 = tl.where(idx_valid[:, None], _e4m3fn_u8_to_f32(u1) * s1, 0.0).to(
            tl.bfloat16
        )

        # Chunk 2 [BLOCK_T, 64]
        u2 = tl.load(
            cache_u8_ptr + tok_data[:, None] + 384 + o64[None, :],
            mask=idx_valid[:, None],
            other=0,
        )
        s2 = _ue8m0_to_f32(
            tl.load(cache_u8_ptr + tok_scale + 6, mask=idx_valid, other=127)
        )[:, None]
        k2 = tl.where(idx_valid[:, None], _e4m3fn_u8_to_f32(u2) * s2, 0.0).to(
            tl.bfloat16
        )

        # Chunk 3 [BLOCK_T, 64] BF16 RoPE
        rope_base = (tok_data + 448) // 2
        k3 = tl.load(
            cache_bf16_ptr + rope_base[:, None] + o64[None, :],
            mask=idx_valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        # Scores [BLOCK_H, BLOCK_T] via Tensor Cores
        scores = tl.dot(q0, tl.trans(k0))
        scores = tl.dot(q1, tl.trans(k1), scores)
        scores = tl.dot(q2, tl.trans(k2), scores)
        scores = tl.dot(q3, tl.trans(k3), scores)
        scores = tl.where(idx_valid[None, :], scores, -1e30)

        scores_log2 = scores * _LOG2E
        tile_max = tl.max(scores_log2, axis=1)
        m_new = tl.maximum(m_i, tile_max)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(scores_log2 - m_new[:, None])
        p = tl.where(idx_valid[None, :], p, 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf = p.to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, k0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, k1)
        acc2 = acc2 * alpha[:, None] + tl.dot(p_bf, k2)
        acc3 = acc3 * alpha[:, None] + tl.dot(p_bf, k3)
        m_i = m_new

    valid_row = l_i > 0.0
    safe_l = tl.where(valid_row, l_i, 1.0)
    inv_l = 1.0 / safe_l
    acc0 = acc0 * inv_l[:, None]
    acc1 = acc1 * inv_l[:, None]
    acc2 = acc2 * inv_l[:, None]
    acc3 = acc3 * inv_l[:, None]
    lse = tl.where(
        valid_row, m_i * (1.0 / _LOG2E) + tl.math.log(safe_l), float("-inf")
    )

    out_s = (pid_s + split_offset).to(tl.int64)
    po_base = (
        pid_m * stride_pom + out_s * stride_pos + h_offs[:, None].to(tl.int64) * stride_poh
    )
    tl.store(PO_ptr + po_base + o256[None, :], acc0, mask=h_mask[:, None])
    tl.store(PO_ptr + po_base + 256 + o128[None, :], acc1, mask=h_mask[:, None])
    tl.store(PO_ptr + po_base + 384 + o64[None, :], acc2, mask=h_mask[:, None])
    tl.store(PO_ptr + po_base + 448 + o64[None, :], acc3, mask=h_mask[:, None])

    pl_base = pid_m * stride_plm + out_s * stride_pls + h_offs.to(tl.int64)
    tl.store(PL_ptr + pl_base, lse, mask=h_mask)


@triton.jit
def _sparse_decode_merge_kernel(
    PO_ptr,  # [M, total_splits, H, 512] float32
    PL_ptr,  # [M, total_splits, H] float32
    sink_ptr,  # [H] float32
    O_ptr,  # [M, H, 512] bf16
    LSE_ptr,  # [M, H] float32
    H: tl.int32,
    total_splits: tl.int32,
    HAS_SINK: tl.constexpr,
    stride_pom: tl.int64,
    stride_pos: tl.int64,
    stride_poh: tl.int64,
    stride_plm: tl.int64,
    stride_pls: tl.int64,
    stride_om: tl.int64,
    stride_oh: tl.int64,
    MAX_SPLITS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_db = tl.program_id(2)

    s_offs = tl.arange(0, MAX_SPLITS)
    s_mask = s_offs < total_splits
    lse_s = tl.load(
        PL_ptr + pid_m * stride_plm + s_offs.to(tl.int64) * stride_pls + pid_h,
        mask=s_mask,
        other=float("-inf"),
    )
    max_data_lse = tl.max(lse_s)
    has_data = max_data_lse > -1e20

    max_lse = max_data_lse
    if HAS_SINK:
        sink_v = tl.load(sink_ptr + pid_h)
        max_lse = tl.maximum(max_data_lse, sink_v)

    w_s = tl.where((lse_s > -1e20) & has_data, tl.exp(lse_s - max_lse), 0.0)
    total_w = tl.sum(w_s)
    if HAS_SINK:
        sink_v = tl.load(sink_ptr + pid_h)
        total_w = tl.where(has_data, total_w + tl.exp(sink_v - max_lse), total_w)

    d_offs = pid_db * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < 512
    po_addrs = (
        pid_m * stride_pom
        + s_offs[:, None].to(tl.int64) * stride_pos
        + pid_h * stride_poh
        + d_offs[None, :]
    )
    po_vals = tl.load(
        PO_ptr + po_addrs, mask=s_mask[:, None] & d_mask[None, :], other=0.0
    )
    merged = tl.sum(po_vals * w_s[:, None], axis=0) / tl.maximum(total_w, 1e-20)
    merged = tl.where(has_data, merged, 0.0)

    tl.store(
        O_ptr + pid_m * stride_om + pid_h * stride_oh + d_offs,
        merged.to(tl.bfloat16),
        mask=d_mask,
    )
    if pid_db == 0:
        final_lse = tl.where(
            has_data, max_lse + tl.math.log(tl.maximum(total_w, 1e-20)), float("-inf")
        )
        tl.store(LSE_ptr + pid_m * H + pid_h, final_lse)


def _decode_pytorch_ref(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    attn_sink: Optional[torch.Tensor],
    softmax_scale: float,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    from sglang.kernels.ops.attention.flash_mla_sm120 import _sm120_sparse_decode_fwd

    B, s_q, H, D = q.shape
    if s_q == 1:
        out, lse = _sm120_sparse_decode_fwd(
            q,
            k_cache,
            indices,
            topk_length,
            attn_sink,
            D,
            softmax_scale,
            extra_k_cache,
            extra_indices,
            extra_topk_length,
        )
        return out, lse
    # Flatten (B, s_q) -> (B*s_q, 1, ...) for reference compatibility
    M = B * s_q
    q_f = q.reshape(M, 1, H, D)
    idx_f = indices.reshape(M, 1, -1)
    tl_f = topk_length.reshape(M) if topk_length is not None else None
    ex_idx_f = extra_indices.reshape(M, 1, -1) if extra_indices is not None else None
    ex_tl_f = extra_topk_length.reshape(M) if extra_topk_length is not None else None
    out, lse = _sm120_sparse_decode_fwd(
        q_f,
        k_cache,
        idx_f,
        tl_f,
        attn_sink,
        D,
        softmax_scale,
        extra_k_cache,
        ex_idx_f,
        ex_tl_f,
    )
    return out.reshape(B, s_q, H, D), lse.reshape(B, H, s_q)


def flash_mla_with_kvcache_sm80(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    head_dim_v: int = 512,
    block_table: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    tile_scheduler_metadata=None,
    softmax_scale: Optional[float] = None,
    is_fp8_kvcache: bool = True,
    indices: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices_in_kvcache: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """SM80 CUDAGraph-safe sparse MLA decode / small-M attention."""
    assert head_dim_v == _DIM_TOTAL and q.shape[-1] == _DIM_TOTAL
    assert indices is not None
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)

    if os.environ.get("XTS_SM80_MLA_REF") == "1":
        return _decode_pytorch_ref(
            q,
            k_cache,
            indices,
            topk_length,
            attn_sink,
            float(softmax_scale),
            extra_k_cache,
            extra_indices_in_kvcache,
            extra_topk_length,
        )

    B, s_q, H, D = q.shape
    M = B * s_q
    q_flat = q.reshape(M, H, D).contiguous()
    main_idx = indices.reshape(M, -1).contiguous()
    main_topk = main_idx.shape[1]

    BLOCK_H = 16 if H <= 16 else 32
    BLOCK_T = 32
    nh_blocks = triton.cdiv(H, BLOCK_H)
    active_q = max(1, M * nh_blocks)

    s_main = (
        max(1, min(32, triton.cdiv(216, active_q), triton.cdiv(main_topk, BLOCK_T)))
        if main_topk > 0
        else 1
    )
    has_extra = (
        extra_k_cache is not None
        and extra_indices_in_kvcache is not None
        and extra_indices_in_kvcache.shape[-1] > 0
    )
    if has_extra:
        ex_idx = extra_indices_in_kvcache.reshape(M, -1).contiguous()
        ex_topk = ex_idx.shape[1]
        s_extra = max(
            1, min(32, triton.cdiv(216, active_q), triton.cdiv(ex_topk, BLOCK_T))
        )
    else:
        ex_idx = None
        ex_topk = 0
        s_extra = 0

    total_splits = s_main + s_extra
    partial_out = torch.empty(
        (M, total_splits, H, D), dtype=torch.float32, device=q.device
    )
    partial_lse = torch.empty(
        (M, total_splits, H), dtype=torch.float32, device=q.device
    )
    empty_i32 = torch.empty(0, dtype=torch.int32, device=q.device)
    empty_f32 = torch.empty(0, dtype=torch.float32, device=q.device)

    def _launch_cache(cache_t, idx_t, tlen_t, topk_n, n_splits, s_off):
        num_pages, page_size = cache_t.shape[0], cache_t.shape[1]
        page_bytes = int(cache_t.stride(0))
        raw_flat = cache_t.as_strided((num_pages * page_bytes,), (1,))
        raw_u8 = raw_flat.view(torch.uint8)
        raw_bf16 = raw_u8.view(torch.bfloat16)
        tps = max(BLOCK_T, triton.cdiv(triton.cdiv(topk_n, n_splits), BLOCK_T) * BLOCK_T)
        tl_ptr = tlen_t.reshape(M).contiguous() if tlen_t is not None else empty_i32
        _sparse_decode_splitkv_kernel[(M, n_splits, nh_blocks)](
            q_flat,
            raw_u8,
            raw_bf16,
            idx_t,
            tl_ptr,
            partial_out,
            partial_lse,
            float(softmax_scale),
            page_size,
            page_bytes,
            int(page_size * _NOPE_ROPE_BYTES),
            H,
            topk_n,
            total_splits,
            s_off,
            tps,
            tlen_t is not None,
            q_flat.stride(0),
            q_flat.stride(1),
            idx_t.stride(0),
            partial_out.stride(0),
            partial_out.stride(1),
            partial_out.stride(2),
            partial_lse.stride(0),
            partial_lse.stride(1),
            BLOCK_H=BLOCK_H,
            BLOCK_T=BLOCK_T,
            num_warps=4,
            num_stages=2,
        )

    _launch_cache(k_cache, main_idx, topk_length, main_topk, s_main, 0)
    if has_extra:
        _launch_cache(extra_k_cache, ex_idx, extra_topk_length, ex_topk, s_extra, s_main)

    out = torch.empty((M, H, D), dtype=torch.bfloat16, device=q.device)
    lse = torch.empty((M, H), dtype=torch.float32, device=q.device)
    sink_ptr = attn_sink.contiguous().float() if attn_sink is not None else empty_f32
    max_splits_pow2 = max(1, triton.next_power_of_2(total_splits))
    BLOCK_D = 128

    _sparse_decode_merge_kernel[(M, H, triton.cdiv(D, BLOCK_D))](
        partial_out,
        partial_lse,
        sink_ptr,
        out,
        lse,
        H,
        total_splits,
        attn_sink is not None,
        partial_out.stride(0),
        partial_out.stride(1),
        partial_out.stride(2),
        partial_lse.stride(0),
        partial_lse.stride(1),
        out.stride(0),
        out.stride(1),
        MAX_SPLITS=max_splits_pow2,
        BLOCK_D=BLOCK_D,
        num_warps=4,
    )

    out_4d = out.reshape(B, s_q, H, D)
    lse_3d = lse.reshape(B, s_q, H).permute(0, 2, 1).contiguous()
    return out_4d, lse_3d


# ---------------------------------------------------------------------------
# 5. Sparse MLA Prefill on flat BF16 KV workspace (Tensor-Core tiled)
# ---------------------------------------------------------------------------


@triton.jit
def _sparse_prefill_fwd_sm80_kernel(
    Q_ptr,  # [T, H, 512] bf16
    KV_ptr,  # [N_kv, 512] bf16
    indices_ptr,  # [T, topk] int32
    topk_len_ptr,  # [T] int32
    sink_ptr,  # [H] float32
    O_ptr,  # [T, H, 512] bf16
    LSE_ptr,  # [T, H] float32
    sm_scale: tl.float32,
    H: tl.int32,
    topk: tl.int32,
    HAS_TOPK_LEN: tl.constexpr,
    HAS_SINK: tl.constexpr,
    stride_qt: tl.int64,
    stride_qh: tl.int64,
    stride_kvt: tl.int64,
    stride_it: tl.int64,
    stride_ot: tl.int64,
    stride_oh: tl.int64,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_hb = tl.program_id(1)
    h_offs = pid_hb * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    d256 = tl.arange(0, 256)
    q_base = pid_t * stride_qt + h_offs[:, None].to(tl.int64) * stride_qh
    q0 = (
        tl.load(Q_ptr + q_base + d256[None, :], mask=h_mask[:, None], other=0.0).to(
            tl.float32
        )
        * sm_scale
    ).to(tl.bfloat16)
    q1 = (
        tl.load(
            Q_ptr + q_base + 256 + d256[None, :], mask=h_mask[:, None], other=0.0
        ).to(tl.float32)
        * sm_scale
    ).to(tl.bfloat16)

    valid_topk = topk
    if HAS_TOPK_LEN:
        valid_topk = tl.minimum(tl.load(topk_len_ptr + pid_t).to(tl.int32), topk)

    m_i = tl.full([BLOCK_H], -1e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, 256], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, 256], dtype=tl.float32)

    t_offs = tl.arange(0, BLOCK_T)
    for t_base in range(0, valid_topk, BLOCK_T):
        t_idx = t_base + t_offs
        t_valid = t_idx < valid_topk
        raw_idx = tl.load(
            indices_ptr + pid_t * stride_it + t_idx, mask=t_valid, other=-1
        )
        idx_valid = t_valid & (raw_idx >= 0)
        safe_idx = tl.where(idx_valid, raw_idx, 0).to(tl.int64)

        kv_row_ptrs = KV_ptr + safe_idx[:, None] * stride_kvt
        k0 = tl.load(
            kv_row_ptrs + d256[None, :], mask=idx_valid[:, None], other=0.0
        ).to(tl.bfloat16)
        k1 = tl.load(
            kv_row_ptrs + 256 + d256[None, :], mask=idx_valid[:, None], other=0.0
        ).to(tl.bfloat16)

        scores = tl.dot(q0, tl.trans(k0))
        scores = tl.dot(q1, tl.trans(k1), scores)
        scores = tl.where(idx_valid[None, :], scores, -1e30)

        scores_log2 = scores * _LOG2E
        tile_max = tl.max(scores_log2, axis=1)
        m_new = tl.maximum(m_i, tile_max)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(scores_log2 - m_new[:, None])
        p = tl.where(idx_valid[None, :], p, 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf = p.to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, k0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, k1)
        m_i = m_new

    has_data = l_i > 0.0
    safe_l = tl.where(has_data, l_i, 1.0)
    lse = tl.where(has_data, m_i * (1.0 / _LOG2E) + tl.math.log(safe_l), float("-inf"))

    inv_denom = 1.0 / safe_l
    if HAS_SINK:
        sink_v = tl.load(sink_ptr + h_offs, mask=h_mask, other=0.0)
        max_comb = tl.maximum(lse, sink_v)
        comb_lse = max_comb + tl.math.log(
            tl.exp(lse - max_comb) + tl.exp(sink_v - max_comb)
        )
        sink_scale = tl.where(has_data, tl.exp(lse - comb_lse), 0.0)
        inv_denom = inv_denom * sink_scale

    inv_denom = tl.where(has_data, inv_denom, 0.0)
    acc0 = acc0 * inv_denom[:, None]
    acc1 = acc1 * inv_denom[:, None]

    o_base = pid_t * stride_ot + h_offs[:, None].to(tl.int64) * stride_oh
    tl.store(O_ptr + o_base + d256[None, :], acc0.to(tl.bfloat16), mask=h_mask[:, None])
    tl.store(
        O_ptr + o_base + 256 + d256[None, :], acc1.to(tl.bfloat16), mask=h_mask[:, None]
    )
    tl.store(LSE_ptr + pid_t * H + h_offs, lse, mask=h_mask)


def flash_mla_sparse_fwd_sm80(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: Optional[float] = None,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SM80 replacement for sgl_kernel.flash_mla.flash_mla_sparse_fwd."""
    assert d_v == _DIM_TOTAL and q.shape[-1] == _DIM_TOTAL
    T, H, D = q.shape
    if kv.ndim == 3:
        assert kv.shape[1] == 1
        kv_2d = kv.squeeze(1)
    else:
        kv_2d = kv
    if not kv_2d.is_contiguous():
        kv_2d = kv_2d.contiguous()
    if not q.is_contiguous():
        q = q.contiguous()
    idx_2d = indices.reshape(T, -1).contiguous()
    topk = idx_2d.shape[1]
    if sm_scale is None:
        sm_scale = D ** (-0.5)

    out = torch.empty((T, H, D), dtype=torch.bfloat16, device=q.device)
    lse = torch.empty((T, H), dtype=torch.float32, device=q.device)
    if T == 0:
        return out, lse, lse

    BLOCK_H = 16 if H <= 16 else 32
    BLOCK_T = 32
    empty_i32 = torch.empty(0, dtype=torch.int32, device=q.device)
    empty_f32 = torch.empty(0, dtype=torch.float32, device=q.device)
    tl_ptr = topk_length.reshape(T).contiguous() if topk_length is not None else empty_i32
    sink_ptr = attn_sink.contiguous().float() if attn_sink is not None else empty_f32

    _sparse_prefill_fwd_sm80_kernel[(T, triton.cdiv(H, BLOCK_H))](
        q,
        kv_2d,
        idx_2d,
        tl_ptr,
        sink_ptr,
        out,
        lse,
        float(sm_scale),
        H,
        topk,
        topk_length is not None,
        attn_sink is not None,
        q.stride(0),
        q.stride(1),
        kv_2d.stride(0),
        idx_2d.stride(0),
        out.stride(0),
        out.stride(1),
        BLOCK_H=BLOCK_H,
        BLOCK_T=BLOCK_T,
        num_warps=4,
        num_stages=2,
    )
    return out, lse, lse


# ---------------------------------------------------------------------------
# 6. Engram FP8 row gather (SM80 uint8 pointer + bitwise E4M3FN & UE8M0)
# ---------------------------------------------------------------------------


@triton.jit
def _engram_gather_sm80_kernel(
    w_ptr,
    s_ptr,
    ids_ptr,
    out_ptr,
    row_lo,
    row_hi,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    idx = tl.load(ids_ptr + row).to(tl.int64)
    owned = (idx >= row_lo) & (idx < row_hi)
    local = tl.where(owned, idx - row_lo, 0)
    w = w_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
    s = s_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
    offs = tl.arange(0, DIM)
    u8_vals = tl.load(w + local * DIM + offs, mask=owned, other=0)
    vals = _e4m3fn_u8_to_f32(u8_vals)
    exps = tl.load(s + local * (DIM // BLK) + offs // BLK, mask=owned, other=127)
    scale = _ue8m0_to_f32(exps)
    out = tl.where(owned, vals * scale, 0.0)
    tl.store(out_ptr + row * DIM + offs, out.to(tl.bfloat16))


def engram_gather_sm80(
    weight_ptr: int,
    scale_ptr: int,
    ids: torch.Tensor,
    out: torch.Tensor,
    dim: int,
    block_size: int,
    row_lo: int = 0,
    row_hi: int = 2**62,
) -> torch.Tensor:
    """SM80 replacement for engram_gather without tl.float8e4nv."""
    n = ids.numel()
    if n:
        _engram_gather_sm80_kernel[(n,)](
            weight_ptr,
            scale_ptr,
            ids,
            out,
            row_lo,
            row_hi,
            DIM=dim,
            BLK=block_size,
        )
    return out
