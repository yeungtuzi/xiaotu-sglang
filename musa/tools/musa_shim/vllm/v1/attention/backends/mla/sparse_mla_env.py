# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Environment controls for the portable Triton sparse MLA path (MUSA shim).

原文件依赖 vllm.platforms；这里改为：非 CUDA（即 MUSA）一律启用可移植 Triton 路径，
其余开关与原实现一致（同名环境变量、同样的默认值语义）。
"""

import os

import torch

import vllm.envs as envs


def is_ampere_or_ada() -> bool:
    return False


def _device_capability_tuple(device):
    return None


def _is_ampere_or_ada_device(device) -> bool:
    return False


def _is_sm12x_device(device) -> bool:
    return False


def _is_triton_fallback_device(device) -> bool:
    return True


def triton_sparse_mla_configured():
    return True


def is_triton_sparse_mla_enabled_for_platform() -> bool:
    return True


def is_triton_sparse_mla_enabled(device) -> bool:
    return True


def triton_sparse_mla_topk_chunk_size() -> int:
    return envs.VLLM_TRITON_MLA_SPARSE_TOPK_CHUNK_SIZE


def triton_sparse_mla_prefill_topk_chunk_size(
    *,
    combined_topk_size: int,
    compress_ratio: int,
    request_count: int,
) -> int:
    """Choose the Triton sparse MLA prefill topk chunk size.

    Keep explicit user overrides authoritative. The auto path uses a larger
    chunk for SM12x C128A single-request prefill to reduce per-request loop
    overhead, but keeps a smaller chunk for the multi-request shape that is
    unstable near 128K context.
    """

    configured_topk = triton_sparse_mla_topk_chunk_size()
    if os.getenv("VLLM_TRITON_MLA_SPARSE_TOPK_CHUNK_SIZE") is not None:
        return min(combined_topk_size, configured_topk)
    if (
        current_platform.is_device_capability_family(120) or is_ampere_or_ada()
    ) and compress_ratio == 128:
        if request_count > 1 and combined_topk_size > 1024:
            configured_topk = min(configured_topk, 256)
        elif request_count == 1 and combined_topk_size > 1024:
            configured_topk = max(configured_topk, 1024)
    return min(combined_topk_size, configured_topk)


def triton_sparse_mla_query_chunk_size() -> int:
    return envs.VLLM_TRITON_MLA_SPARSE_QUERY_CHUNK_SIZE


def triton_sparse_mla_head_block_size() -> int | None:
    value = envs.VLLM_TRITON_MLA_SPARSE_HEAD_BLOCK_SIZE
    if value in (1, 2, 4):
        return value
    return None


def triton_sparse_mla_matmul_decode_enabled() -> bool:
    configured = envs.VLLM_TRITON_MLA_SPARSE_MATMUL_DECODE
    if configured is not None:
        return configured
    return current_platform.is_device_capability_family(120) or is_ampere_or_ada()
