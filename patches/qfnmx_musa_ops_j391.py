"""MUSA 上替换 qsa 的 nvcc-JIT 融合内核（第一版：正确性优先，热点后续再换 Triton）。

被替换的 JIT 内核（都在 `kernels/ops/attention/dsv4/norm_rope.py`）：
- `fused_q_norm_rope`       : 主 MLA 的 Q —— 无权重 RMSNorm（rtol: rsqrt(mean(x^2)+eps)）+ RoPE(末 64 维)
- `fused_norm_rope_inplace` : 无权重 RMSNorm + RoPE，原地
两者都是 **weightless**（JIT 源码 `main_norm_rope.cuh` 确认：只乘 `rsqrt(mean(x^2)+eps)`，不乘 weight）。

RoPE 约定：交错式 `(2i, 2i+1)` 成对旋转，`freqs_cis` 为复数表，按 position 取行。
这里复用 qsa 自带的 Triton 实现 `apply_rotary_emb_triton`（rope.py），RMSNorm 用 torch。
"""
from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


def _rms_norm_weightless(x: torch.Tensor, eps: float) -> torch.Tensor:
    v = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    return (x.to(torch.float32) * torch.rsqrt(v + eps)).to(x.dtype)


def fused_q_norm_rope_triton(
    q_input: torch.Tensor,
    q_output: torch.Tensor,
    eps: Optional[float],
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """等价于 JIT 的 `fused_q_norm_rope`：可选 RMSNorm + 末 rope_dim 维 RoPE，写入 q_output。"""
    from sglang.kernels.ops.attention.dsv4.rope import apply_rotary_emb_triton

    if eps is not None:
        q_output.copy_(_rms_norm_weightless(q_input, float(eps)))
    else:
        q_output.copy_(q_input)

    rope_dim = 2 * freqs_cis.shape[-1]
    tail = q_output[..., -rope_dim:]
    apply_rotary_emb_triton(tail, freqs_cis, positions=positions)


def fused_norm_rope_inplace_triton_musa(
    kv: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    freq_cis: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """等价于 JIT 的 `fused_norm_rope_inplace`：无权重 RMSNorm + 末维 RoPE，原地修改 kv。"""
    from sglang.kernels.ops.attention.dsv4.rope import apply_rotary_emb_triton

    rope_dim = 2 * freq_cis.shape[-1]
    normed = _rms_norm_weightless(kv, float(eps))
    if weight is not None:
        normed = normed * weight.to(normed.dtype)
    kv.copy_(normed)
    apply_rotary_emb_triton(kv[..., -rope_dim:], freq_cis, positions=positions)


def fused_k_norm_rope_store_musa(
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    page_size: int,
    layout,
    q=None,
) -> None:
    """Fused K RMSNorm + RoPE + FP8 quantize + paged V4 block store."""
    from sglang.kernels.ops.kvcache.qfnmx_kstore_fused import k_norm_rope_store

    assert q is None, "MUSA path does not fuse query rope into the K store"
    k_norm_rope_store(
        kv, kv_weight, float(eps), freqs_cis, positions, kvcache, out_loc, int(page_size)
    )


def flash_mla_sparse_fwd_musa(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
):
    """Triton sparse MLA prefill replacement for FlashMLA on MUSA."""
    from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
        accumulate_indexed_sparse_mla_attention_chunk,
        finish_sparse_mla_attention_with_sink,
    )

    if q.dim() == 4:
        assert q.shape[1] == 1
        q = q[:, 0]
    kv_flat = kv.reshape(-1, kv.shape[-1])
    idx = indices[:, 0] if indices.dim() == 3 else indices
    T, H, D = q.shape
    _rows = kv_flat.shape[0]
    idx = torch.where((idx >= 0) & (idx < _rows), idx, torch.full_like(idx, -1))

    idx_i32 = idx.to(torch.int32)
    max_score = torch.full((T, H), float("-inf"), dtype=torch.float32, device=q.device)
    denom = torch.zeros((T, H), dtype=torch.float32, device=q.device)
    # Only skip zero-init when the 2-pass kernel unconditionally overwrites every element
    # from register zeros; the multihead fallback loads acc (0.0 * NaN = NaN on recycled VRAM).
    _will_overwrite_acc = (
        D == 512
        and H == 64
        and T >= 256
        and 32 <= int(idx_i32.shape[1]) <= 2048
        and q.stride(2) == 1
        and kv_flat.stride(1) == 1
        and idx_i32.stride(1) == 1
    )
    acc = (
        torch.empty((T, H, D), dtype=torch.float32, device=q.device)
        if _will_overwrite_acc
        else torch.zeros((T, H, D), dtype=torch.float32, device=q.device)
    )

    accumulate_indexed_sparse_mla_attention_chunk(
        q, kv_flat, idx_i32, topk_length.to(torch.int32),
        float(sm_scale), max_score, denom, acc, 0,
    )

    out = torch.empty((T, H, d_v), dtype=q.dtype, device=q.device)
    if attn_sink is not None:
        finish_sparse_mla_attention_with_sink(max_score, denom, acc, attn_sink, out)
    else:
        _mla_epilogue_kernel[(T, H)](
            acc, denom, out, H, D, d_v, triton.next_power_of_2(d_v),
            num_warps=4,
        )
    return out, None, None


@triton.jit
def _mla_epilogue_kernel(acc_ptr, den_ptr, out_ptr,
                         H, D: tl.constexpr, D_OUT: tl.constexpr, BLOCK: tl.constexpr):
    """Fused single-pass `acc / denom -> bf16` epilogue."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, BLOCK)
    m = d < D_OUT
    row = acc_ptr + (t * H + h) * D
    a = tl.load(row + d, mask=m, other=0.0)
    den = tl.load(den_ptr + t * H + h)
    o = a / tl.maximum(den, 1e-30)
    tl.store(out_ptr + (t * H + h) * D_OUT + d, o.to(tl.bfloat16), mask=m)


_PAGE_SIZE = 256


def flash_mla_with_kvcache_musa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    head_dim_v: int,
    block_table=None,
    cache_seqlens=None,
    tile_scheduler_metadata=None,
    softmax_scale: float = 1.0,
    is_fp8_kvcache: bool = True,
    indices=None,
    topk_length=None,
    attn_sink=None,
    extra_k_cache=None,
    extra_indices_in_kvcache=None,
    extra_topk_length=None,
    **_ignored,
):
    """Triton sparse MLA decode replacement for FlashMLA on MUSA."""
    from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
        finish_sparse_mla_attention_with_sink as _finish,
    )
    from sglang.kernels.ops.attention.dsv4.qfnmx_interleaved_mla import (
        accumulate_interleaved_decode as _acc,
    )

    if q.dim() == 4:
        assert q.shape[1] == 1
        q = q[:, 0]
    T, H, D = q.shape
    assert D == 512, f"expect 512 q dim, got {D}"

    max_score = torch.full((T, H), float("-inf"), dtype=torch.float32, device=q.device)
    denom = torch.zeros((T, H), dtype=torch.float32, device=q.device)
    acc = torch.zeros((T, H, D), dtype=torch.float32, device=q.device)

    def _slots(idx):
        if idx.dim() == 3:
            assert idx.shape[1] == 1
            idx = idx[:, 0]
        return idx.to(torch.int32)

    if k_cache.dtype != torch.uint8:
        k_cache = k_cache.view(torch.uint8)
    if extra_k_cache is not None and extra_k_cache.dtype != torch.uint8:
        extra_k_cache = extra_k_cache.view(torch.uint8)

    slots = _slots(indices)
    lens = topk_length.to(torch.int32) if topk_length is not None else torch.full(
        (T,), slots.shape[1], dtype=torch.int32, device=q.device
    )
    _acc(q, k_cache, slots, lens, _PAGE_SIZE, float(softmax_scale), max_score, denom, acc, 0, 2)

    if extra_k_cache is not None and extra_indices_in_kvcache is not None:
        e_slots = _slots(extra_indices_in_kvcache)
        e_lens = (
            extra_topk_length.to(torch.int32)
            if extra_topk_length is not None
            else torch.full((T,), e_slots.shape[1], dtype=torch.int32, device=q.device)
        )
        _acc(q, extra_k_cache, e_slots, e_lens, _PAGE_SIZE, float(softmax_scale), max_score, denom, acc, 0, 2)

    out = torch.empty((T, H, head_dim_v), dtype=q.dtype, device=q.device)
    if attn_sink is not None:
        _finish(max_score, denom, acc, attn_sink, out)
    else:
        out.copy_((acc / denom.unsqueeze(-1).clamp_min(1e-30))[..., :head_dim_v].to(q.dtype))
    return (out.unsqueeze(1), None, None)
