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

_FAST_TOPK_SUPPORTED_K = (512, 2048)

# Persistent zero row-start buffers keyed by (device, batch): decode rows
# start at zero, and reusing one buffer removes the zeros fill kernel from
# every fast_topk call. The kernel only reads it and CUDA graphs need the
# stable address, which the cache provides.
_ZERO_ROW_STARTS: dict = {}


@cache_once
def _jit_fast_topk_module(topk: int) -> Module:
    """Compile and cache the JIT fast top-k module for a given k."""
    # Checks on the compile key live here, not in `fast_topk`: `cache_once`
    # keys on `topk`, so this runs once per specialisation.
    if topk not in _FAST_TOPK_SUPPORTED_K:
        raise RuntimeError(
            f"Unsupported topk {topk}. Supported: {_FAST_TOPK_SUPPORTED_K}"
        )
    args = make_cpp_args(topk, is_arch_support_pdl())
    return load_jit(
        "fast_topk",
        *args,
        cuda_files=["elementwise/fast_topk.cuh"],
        cuda_wrappers=[("fast_topk", f"FastTopKKernel<{args}>::run")],
    )


def fast_topk(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Per-row top-k selection over a fp32 score matrix.

    Row b selects the `topk` largest values in
    ``score[b, row_starts[b] : row_starts[b] + lengths[b]]`` and returns their
    indices relative to ``row_starts[b]``. Slots beyond ``lengths[b]`` are -1.
    Output order within a row is unspecified (atomic collection order).

    Parameters
    ----------
    score      : CUDA fp32 tensor [B, L]
    lengths    : CUDA int32 tensor [B]
    topk       : number of indices per row; 512 or 2048
    row_starts : optional CUDA int32 tensor [B]; defaults to zeros

    Returns
    -------
    CUDA int32 tensor [B, topk]
    """
    batch = score.shape[0]
    if row_starts is None:
        key = (score.device, batch)
        row_starts = _ZERO_ROW_STARTS.get(key)
        if row_starts is None:
            row_starts = torch.zeros(batch, dtype=torch.int32, device=score.device)
            if not torch.cuda.is_current_stream_capturing():
                # Never cache a capture-pool tensor: a graph may later free
                # its pool while this cache still hands the address out.
                # Warmup runs eagerly first, so capture always finds a cached
                # eager-addressed (permanently live) buffer.
                _ZERO_ROW_STARTS[key] = row_starts
    indices = score.new_empty((batch, topk), dtype=torch.int32)

    # 【MUSA 移植补丁 P10】fast_topk 只有 nvcc JIT 实现。MUSA 上用等价的
    # 向量化 torch 实现：掩掉 row 之外的位置取 topk，再把索引换回行内相对值，
    # 超出 lengths 的槽位填 -1（与 docstring 语义一致）。
    from sglang.srt.utils import is_musa as _is_musa

    if _is_musa():
        L = score.shape[1]
        off = torch.arange(L, device=score.device, dtype=torch.int32)[None, :]
        start = row_starts.to(torch.int32)[:, None]
        end = start + lengths.to(torch.int32)[:, None]
        mask = (off >= start) & (off < end)
        masked = score.masked_fill(~mask, float("-inf"))
        k = min(int(topk), L)
        _, idx = torch.topk(masked, k, dim=-1)
        idx = (idx.to(torch.int32) - start)
        col = torch.arange(k, device=score.device, dtype=torch.int32)[None, :]
        idx = torch.where(col < lengths.to(torch.int32)[:, None], idx, -1)
        if k < int(topk):
            idx = torch.nn.functional.pad(idx, (0, int(topk) - k), value=-1)
        indices.copy_(idx)
        return indices

    module = _jit_fast_topk_module(topk)
    module.fast_topk(score, row_starts, indices, lengths)
    return indices
