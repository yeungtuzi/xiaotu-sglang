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
