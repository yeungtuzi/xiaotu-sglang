from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_grouped_gemma_rmsnorm_module(group_size: int, dtype: torch.dtype) -> Module:
    """Compile and cache the JIT grouped Gemma RMSNorm module."""
    # Validation sits under `cache_once`: once per (group_size, dtype) specialisation,
    # not once per call.
    if dtype not in (torch.bfloat16, torch.float16):
        raise RuntimeError(f"Unsupported dtype {dtype}. Supported: bfloat16, float16")
    if group_size <= 0 or group_size % 512 != 0:
        raise RuntimeError(
            f"Unsupported group_size {group_size}. Must be a multiple of 512."
        )
    args = make_cpp_args(group_size, is_arch_support_pdl(), dtype)
    return load_jit(
        "grouped_gemma_rmsnorm",
        *args,
        cuda_files=["elementwise/grouped_gemma_rmsnorm.cuh"],
        cuda_wrappers=[
            ("grouped_gemma_rmsnorm", f"GroupedGemmaRMSNormKernel<{args}>::run")
        ],
    )


def grouped_gemma_rmsnorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Grouped Gemma-style RMSNorm: out = x * rsqrt(mean(x^2) + eps) * (1 + weight).

    The last dimension is split into groups of `group_size` elements; variance
    is computed per group. With group_size == input.size(-1) this reduces to a
    plain Gemma RMSNorm.

    Supported dtypes: torch.bfloat16, torch.float16.

    Parameters
    ----------
    input      : CUDA tensor [..., hidden_size], hidden_size % group_size == 0
    weight     : CUDA tensor [hidden_size]
    group_size : elements per variance group (multiple of 512)
    eps        : RMSNorm epsilon
    out        : optional pre-allocated output tensor (same shape/dtype as input)

    Returns
    -------
    Normalized tensor, same shape/dtype as input.
    """
    hidden_size = input.size(-1)
    x = input.reshape(-1, hidden_size)
    if out is None:
        out = torch.empty_like(x)
    else:
        out = out.reshape(-1, hidden_size)

    # 【MUSA 移植补丁 P5】该 op 只有 nvcc JIT 实现，MUSA 上没有 nvcc。
    # 用等价的 eager 实现（分组求方差 → rsqrt → 乘 (1+weight)）兜底。
    from sglang.srt.utils import is_musa as _is_musa

    if _is_musa():
        if _os_ggn.environ.get("QFNMX_GGN_TRITON", "1") == "1":
            # QFNMX_GGN_TRITON: 单 kernel 融合（替代 12 个 eager 算子）
            _qfnmx_ggn_triton(x, weight, out, hidden_size, group_size, eps)
            return out.reshape(input.shape)
        n_groups = hidden_size // group_size
        xg = x.view(-1, n_groups, group_size)
        inv = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
        w = (1.0 + weight.view(n_groups, group_size)).to(x.dtype)
        out.copy_((xg * inv * w).view(-1, hidden_size))
        return out.reshape(input.shape)

    module = _jit_grouped_gemma_rmsnorm_module(group_size, input.dtype)
    module.grouped_gemma_rmsnorm(x, weight, out, eps)
    return out.reshape(input.shape)


# ================= QFNMX_GGN_TRITON =================
import os as _os_ggn

import triton as _tl
import triton.language as _tll


@_tl.jit
def _qfnmx_ggn_kernel(X, W, OUT, hidden, group_size, eps, BLOCK: _tll.constexpr):
    row = _tll.program_id(0)
    g = _tll.program_id(1)
    offs = _tll.arange(0, BLOCK)
    mask = offs < group_size
    base = row * hidden + g * group_size
    x = _tll.load(X + base + offs, mask=mask, other=0.0).to(_tll.float32)
    var = _tll.sum(x * x, axis=0) / group_size
    inv = _tll.rsqrt(var + eps)
    w = _tll.load(W + g * group_size + offs, mask=mask, other=0.0).to(_tll.float32)
    y = x * inv * (1.0 + w)
    _tll.store(OUT + base + offs, y.to(OUT.dtype.element_ty), mask=mask)


def _qfnmx_ggn_triton(x, weight, out, hidden_size, group_size, eps):
    xc = x if x.is_contiguous() else x.contiguous()
    n_rows = xc.shape[0]
    n_groups = hidden_size // group_size
    block = _tl.next_power_of_2(int(group_size))
    _qfnmx_ggn_kernel[(n_rows, n_groups)](
        xc, weight, out, hidden_size, group_size, float(eps), BLOCK=block
    )
    return out
# =============== end QFNMX_GGN_TRITON ===============
