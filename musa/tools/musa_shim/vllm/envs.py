"""最小 envs 垫片：只提供 sparse MLA 相关开关（默认走 Triton 可移植路径）。"""
import os


def _b(name, default=False):
    v = os.environ.get(name)
    if v is None:
        return default
    return v.lower() in ("1", "true", "yes")


# 强制启用可移植 Triton sparse MLA（MUSA 上没有 FlashMLA）
VLLM_USE_TRITON_SPARSE_MLA = _b("VLLM_USE_TRITON_SPARSE_MLA", True)
VLLM_TRITON_SPARSE_MLA_TOPK_CHUNK_SIZE = int(os.environ.get("VLLM_TRITON_SPARSE_MLA_TOPK_CHUNK_SIZE", "512"))
VLLM_TRITON_SPARSE_MLA_PREFILL_TOPK_CHUNK_SIZE = int(os.environ.get("VLLM_TRITON_SPARSE_MLA_PREFILL_TOPK_CHUNK_SIZE", "0"))
VLLM_TRITON_SPARSE_MLA_QUERY_CHUNK_SIZE = int(os.environ.get("VLLM_TRITON_SPARSE_MLA_QUERY_CHUNK_SIZE", "0"))
VLLM_TRITON_SPARSE_MLA_HEAD_BLOCK_SIZE = int(os.environ.get("VLLM_TRITON_SPARSE_MLA_HEAD_BLOCK_SIZE", "0"))

FP8_E4M3_MAX = 448.0
