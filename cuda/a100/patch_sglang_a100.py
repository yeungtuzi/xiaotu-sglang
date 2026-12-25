#!/usr/bin/env python3
"""Idempotent anchored patcher for SGLang (98fce73d5) on A100 SM80.

Usage:
  python3 patch_sglang_a100.py --sglang-root /path/to/sglang/python/sglang --check
  python3 patch_sglang_a100.py --sglang-root /path/to/sglang/python/sglang
"""
from __future__ import annotations

import argparse
import importlib.util
import pathlib
import shutil
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class PatchEntry:
    name: str
    rel_path: str
    marker: str
    old: str
    new: str


PATCHES: list[PatchEntry] = [
    PatchEntry(
        name="dsa_backend_optional_deep_gemm",
        rel_path="srt/layers/attention/dsa_backend.py",
        marker="XTS_A100_OPTIONAL_DEEPGEMM",
        old=(
            "if is_cuda():\n"
            "    import deep_gemm\n"
        ),
        new=(
            "if is_cuda():\n"
            "    # XTS_A100_OPTIONAL_DEEPGEMM: SM80 lacks native FP8 / DeepGEMM.\n"
            "    try:\n"
            "        import deep_gemm\n"
            "    except ImportError:\n"
            "        deep_gemm = None\n"
        ),
    ),
    PatchEntry(
        name="gptq_marlin_fp8_g32_macro",
        rel_path="kernels/jit/csrc/gemm/marlin/gptq_marlin.cuh",
        marker="XTS_A100_MARLIN_FP8_G32_DEF",
        old=(
            "#define BIGGROUP_GET_IF(W_TYPE)            \\\n"
            "  BIGGROUP_GET_IF_M1(W_TYPE, 8, 8, 256)    \\\n"
            "  BIGGROUP_GET_IF_M1(W_TYPE, 8, 4, 128)    \\\n"
            "  BIGGROUP_GET_IF_M1(W_TYPE, 4, 8, 128)    \\\n"
            "  BIGGROUP_GET_IF_M234(W_TYPE, 16, 4, 256) \\\n"
            "  BIGGROUP_GET_IF_M234(W_TYPE, 8, 4, 128)  \\\n"
            "  BIGGROUP_GET_IF_M234(W_TYPE, 4, 8, 128)\n"
        ),
        new=(
            "#define BIGGROUP_GET_IF(W_TYPE)            \\\n"
            "  BIGGROUP_GET_IF_M1(W_TYPE, 8, 8, 256)    \\\n"
            "  BIGGROUP_GET_IF_M1(W_TYPE, 8, 4, 128)    \\\n"
            "  BIGGROUP_GET_IF_M1(W_TYPE, 4, 8, 128)    \\\n"
            "  BIGGROUP_GET_IF_M234(W_TYPE, 16, 4, 256) \\\n"
            "  BIGGROUP_GET_IF_M234(W_TYPE, 8, 4, 128)  \\\n"
            "  BIGGROUP_GET_IF_M234(W_TYPE, 4, 8, 128)\n"
            "\n"
            "// XTS_A100_MARLIN_FP8_G32_DEF: instantiate group_blocks == 2 (group_size=32) for ds41f FP8 linears.\n"
            "#define FP8_GET_IF_M1(W_TYPE, N_BLOCKS, K_BLOCKS, NUM_THREADS)     \\\n"
            "  _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, true, -1, NUM_THREADS, false)  \\\n"
            "  _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, true, 2, NUM_THREADS, false)   \\\n"
            "  _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, true, 8, NUM_THREADS, false)   \\\n"
            "  _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, false, -1, NUM_THREADS, false) \\\n"
            "  _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, false, 2, NUM_THREADS, false)  \\\n"
            "  _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, false, 8, NUM_THREADS, false)\n"
            "\n"
            "#define FP8_GET_IF_M234(W_TYPE, N_BLOCKS, K_BLOCKS, NUM_THREADS)   \\\n"
            "  _GET_IF(W_TYPE, 2, N_BLOCKS, K_BLOCKS, false, -1, NUM_THREADS, false) \\\n"
            "  _GET_IF(W_TYPE, 2, N_BLOCKS, K_BLOCKS, false, 2, NUM_THREADS, false)  \\\n"
            "  _GET_IF(W_TYPE, 2, N_BLOCKS, K_BLOCKS, false, 8, NUM_THREADS, false)  \\\n"
            "  _GET_IF(W_TYPE, 3, N_BLOCKS, K_BLOCKS, false, -1, NUM_THREADS, false) \\\n"
            "  _GET_IF(W_TYPE, 3, N_BLOCKS, K_BLOCKS, false, 2, NUM_THREADS, false)  \\\n"
            "  _GET_IF(W_TYPE, 3, N_BLOCKS, K_BLOCKS, false, 8, NUM_THREADS, false)  \\\n"
            "  _GET_IF(W_TYPE, 4, N_BLOCKS, K_BLOCKS, false, -1, NUM_THREADS, false) \\\n"
            "  _GET_IF(W_TYPE, 4, N_BLOCKS, K_BLOCKS, false, 2, NUM_THREADS, false)  \\\n"
            "  _GET_IF(W_TYPE, 4, N_BLOCKS, K_BLOCKS, false, 8, NUM_THREADS, false)\n"
            "\n"
            "#define FP8_GET_IF(W_TYPE)            \\\n"
            "  FP8_GET_IF_M1(W_TYPE, 8, 8, 256)    \\\n"
            "  FP8_GET_IF_M1(W_TYPE, 8, 4, 128)    \\\n"
            "  FP8_GET_IF_M1(W_TYPE, 4, 8, 128)    \\\n"
            "  FP8_GET_IF_M234(W_TYPE, 16, 4, 256) \\\n"
            "  FP8_GET_IF_M234(W_TYPE, 8, 4, 128)  \\\n"
            "  FP8_GET_IF_M234(W_TYPE, 4, 8, 128)\n"
        ),
    ),
    PatchEntry(
        name="gptq_marlin_fp8_g32_call",
        rel_path="kernels/jit/csrc/gemm/marlin/gptq_marlin.cuh",
        marker="XTS_A100_MARLIN_FP8_G32_CALL",
        old="  BIGGROUP_GET_IF(host::kFE4M3fn)\n",
        new=(
            "  // XTS_A100_MARLIN_FP8_G32_CALL\n"
            "  FP8_GET_IF(host::kFE4M3fn)\n"
        ),
    ),
    # Patch 3: Fp8MoEMethod E8M0 scale dtype + attach CPU/Tile-Ring engine
    PatchEntry(
        name="fp8_fp4_scale_e8m0_cpu_experts",
        rel_path="srt/layers/quantization/fp8.py",
        marker="XTS_A100_FP4_SCALE_E8M0",
        old=(
            "        if is_fp4_expert:\n"
            "            fp4_block_k = 32\n"
            "            if fp4_scale_dtype is None:\n"
            "                fp4_scale_dtype = (\n"
            "                    torch.float8_e8m0fnu if _use_aiter or is_xpu() else torch.float32\n"
            "                )\n"
        ),
        new=(
            "        if is_fp4_expert:\n"
            "            fp4_block_k = 32\n"
            "            import os as _xts_os\n"
            "            # XTS_A100_FP4_SCALE_E8M0\n"
            "            if fp4_scale_dtype is None:\n"
            "                fp4_scale_dtype = (\n"
            "                    torch.float8_e8m0fnu\n"
            "                    if (_use_aiter or is_xpu() or _xts_os.environ.get(\"XTS_CPU_EXPERTS\") == \"1\")\n"
            "                    else torch.float32\n"
            "                )\n"
        ),
    ),
    PatchEntry(
        name="fp8_process_weights_cpu_hybrid_moe",
        rel_path="srt/layers/quantization/fp8.py",
        marker="XTS_A100_ATTACH_CPU_MOE",
        old=(
            "            if self.is_fp4_expert:\n"
            "                if _is_npu:\n"
            "                    self._process_npu_fp4_expert_weights(layer)\n"
            "                    return\n"
        ),
        new=(
            "            if self.is_fp4_expert:\n"
            "                import os as _xts_os\n"
            "                # XTS_A100_ATTACH_CPU_MOE\n"
            "                if _xts_os.environ.get(\"XTS_CPU_EXPERTS\") == \"1\":\n"
            "                    from sglang.srt.layers.moe.cuda_hybrid_moe import attach_cpu_moe_engine\n"
            "                    attach_cpu_moe_engine(layer)\n"
            "                    return\n"
            "                if _is_npu:\n"
            "                    self._process_npu_fp4_expert_weights(layer)\n"
            "                    return\n"
        ),
    ),
    # Patch 4: FusedMoE CPU allocation during __init__ + hybrid forward hook
    PatchEntry(
        name="fused_moe_cpu_create_weights",
        rel_path="srt/layers/moe/fused_moe_triton/layer.py",
        marker="XTS_A100_CPU_CREATE_WEIGHTS",
        old=(
            "        self.quant_method.create_weights(\n"
            "            layer=self,\n"
            "            num_experts=self.num_local_experts,\n"
            "            hidden_size=hidden_size,\n"
            "            intermediate_size_per_partition=self.intermediate_size_per_partition,\n"
            "            params_dtype=params_dtype,\n"
            "            weight_loader=(\n"
            "                self.weight_loader\n"
            "                if not use_weight_loader_fused\n"
            "                else self.weight_loader_fused\n"
            "            ),\n"
            "            with_bias=with_bias,\n"
            "            moe_intermediate_size=intermediate_size,\n"
            "        )\n"
        ),
        new=(
            "        import os as _xts_os\n"
            "        # XTS_A100_CPU_CREATE_WEIGHTS\n"
            "        if (\n"
            "            _xts_os.environ.get(\"XTS_CPU_EXPERTS\") == \"1\"\n"
            "            and getattr(self.quant_method, \"is_fp4_expert\", False)\n"
            "        ):\n"
            "            self._xts_cpu_experts = True\n"
            "            with torch.device(\"cpu\"):\n"
            "                self.quant_method.create_weights(\n"
            "                    layer=self,\n"
            "                    num_experts=self.num_local_experts,\n"
            "                    hidden_size=hidden_size,\n"
            "                    intermediate_size_per_partition=self.intermediate_size_per_partition,\n"
            "                    params_dtype=params_dtype,\n"
            "                    weight_loader=(\n"
            "                        self.weight_loader\n"
            "                        if not use_weight_loader_fused\n"
            "                        else self.weight_loader_fused\n"
            "                    ),\n"
            "                    with_bias=with_bias,\n"
            "                    moe_intermediate_size=intermediate_size,\n"
            "                )\n"
            "        else:\n"
            "            self.quant_method.create_weights(\n"
            "                layer=self,\n"
            "                num_experts=self.num_local_experts,\n"
            "                hidden_size=hidden_size,\n"
            "                intermediate_size_per_partition=self.intermediate_size_per_partition,\n"
            "                params_dtype=params_dtype,\n"
            "                weight_loader=(\n"
            "                    self.weight_loader\n"
            "                    if not use_weight_loader_fused\n"
            "                    else self.weight_loader_fused\n"
            "                ),\n"
            "                with_bias=with_bias,\n"
            "                moe_intermediate_size=intermediate_size,\n"
            "            )\n"
        ),
    ),
    PatchEntry(
        name="fused_moe_forward_hybrid",
        rel_path="srt/layers/moe/fused_moe_triton/layer.py",
        marker="XTS_A100_HYBRID_FORWARD",
        old=(
            "    def forward(\n"
            "        self,\n"
            "        hidden_states: torch.Tensor,\n"
            "        topk_output: TopKOutput,\n"
            "        pre_quant_input: Optional[Tuple] = None,\n"
            "    ):\n"
            "        if self._use_ascend_fuseep:\n"
        ),
        new=(
            "    def forward(\n"
            "        self,\n"
            "        hidden_states: torch.Tensor,\n"
            "        topk_output: TopKOutput,\n"
            "        pre_quant_input: Optional[Tuple] = None,\n"
            "    ):\n"
            "        # XTS_A100_HYBRID_FORWARD\n"
            "        if (\n"
            "            getattr(self, \"_xts_cpu_moe_engine\", None) is not None\n"
            "            or getattr(self, \"_xts_is_mtp_gpu\", False)\n"
            "        ):\n"
            "            from sglang.srt.layers.moe.cuda_hybrid_moe import forward_hybrid_moe\n"
            "            return forward_hybrid_moe(self, hidden_states, topk_output)\n"
            "        if self._use_ascend_fuseep:\n"
        ),
    ),
    # Patch 5: deepseek_v4_backend SM80 sparse MLA metadata, decode, prefill
    PatchEntry(
        name="dsv4_backend_sm80_metadata",
        rel_path="srt/layers/attention/deepseek_v4_backend.py",
        marker="XTS_A100_SM80_META",
        old=(
            "def _create_flashmla_metadata():\n"
            "    if get_platform().is_sm120 or _is_xpu:\n"
            "        return None\n"
        ),
        new=(
            "def _create_flashmla_metadata():\n"
            "    # XTS_A100_SM80_META\n"
            "    if get_platform().is_sm120 or _is_xpu or (\n"
            "        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 9\n"
            "    ):\n"
            "        return None\n"
        ),
    ),
    PatchEntry(
        name="dsv4_backend_sm80_decode",
        rel_path="srt/layers/attention/deepseek_v4_backend.py",
        marker="XTS_A100_SM80_DECODE",
        old=(
            "            else:\n"
            "                if _is_xpu:\n"
            "                    from sgl_kernel import flash_mla_with_kvcache\n"
        ),
        new=(
            "            elif torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 8:\n"
            "                # XTS_A100_SM80_DECODE\n"
            "                from sglang.kernels.ops.attention.sm80_sparse_mla import (\n"
            "                    flash_mla_with_kvcache_sm80,\n"
            "                )\n"
            "                o = flash_mla_with_kvcache_sm80(\n"
            "                    q=q,\n"
            "                    k_cache=swa_k_cache,\n"
            "                    head_dim_v=self.head_dim_v,\n"
            "                    block_table=None,\n"
            "                    cache_seqlens=None,\n"
            "                    tile_scheduler_metadata=flashmla_metadata,\n"
            "                    softmax_scale=self.softmax_scale,\n"
            "                    is_fp8_kvcache=True,\n"
            "                    indices=swa_page_indices,\n"
            "                    topk_length=swa_topk_lengths,\n"
            "                    attn_sink=attn_sink,\n"
            "                    extra_k_cache=extra_k_cache,\n"
            "                    extra_indices_in_kvcache=extra_indices,\n"
            "                    extra_topk_length=extra_topk_lengths,\n"
            "                )[0]\n"
            "            else:\n"
            "                if _is_xpu:\n"
            "                    from sgl_kernel import flash_mla_with_kvcache\n"
        ),
    ),
    PatchEntry(
        name="dsv4_backend_sm80_prefill",
        rel_path="srt/layers/attention/deepseek_v4_backend.py",
        marker="XTS_A100_SM80_PREFILL",
        old=(
            "        if _is_xpu:\n"
            "            from sgl_kernel import flash_mla_sparse_fwd\n"
            "        else:\n"
            "            from sgl_kernel.flash_mla import flash_mla_sparse_fwd\n"
        ),
        new=(
            "        # XTS_A100_SM80_PREFILL\n"
            "        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 8:\n"
            "            from sglang.kernels.ops.attention.sm80_sparse_mla import (\n"
            "                flash_mla_sparse_fwd_sm80 as flash_mla_sparse_fwd,\n"
            "            )\n"
            "        elif _is_xpu:\n"
            "            from sgl_kernel import flash_mla_sparse_fwd\n"
            "        else:\n"
            "            from sgl_kernel.flash_mla import flash_mla_sparse_fwd\n"
        ),
    ),
    # Patch 6: MqaAttentionBase._kernel_num_heads avoids 2x head pad on SM80 TP>1
    PatchEntry(
        name="dsv4_mqa_kernel_num_heads_sm80",
        rel_path="srt/models/deepseek_v4.py",
        marker="XTS_A100_SM80_HEADS",
        old=(
            "    def _kernel_num_heads(self, num_tokens: int) -> int:\n"
            "        if self.attn_tp_size == 1:\n"
            "            return self.n_local_heads\n"
        ),
        new=(
            "    def _kernel_num_heads(self, num_tokens: int) -> int:\n"
            "        # XTS_A100_SM80_HEADS\n"
            "        if self.attn_tp_size == 1 or (\n"
            "            torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 8\n"
            "        ):\n"
            "            return self.n_local_heads\n"
        ),
    ),
    # Patch 7: SM80 uint8 Triton replacements for fp8e4nv kernels (quant, dequant, SetKAndS)
    PatchEntry(
        name="dsv4_quant_k_cache_sm80",
        rel_path="kernels/ops/attention/dsv4/quant_k_cache.py",
        marker="XTS_A100_SM80_QUANT_KCACHE",
        old=(
            "def quant_to_nope_fp8_rope_bf16_pack_triton(\n"
            "    k_bf16: torch.Tensor,\n"
            ") -> NopeFp8RopeBf16Pack:\n"
        ),
        new=(
            "def quant_to_nope_fp8_rope_bf16_pack_triton(\n"
            "    k_bf16: torch.Tensor,\n"
            ") -> NopeFp8RopeBf16Pack:\n"
            "    # XTS_A100_SM80_QUANT_KCACHE\n"
            "    if k_bf16.is_cuda and torch.cuda.get_device_capability(k_bf16.device)[0] < 9:\n"
            "        from sglang.kernels.ops.attention.sm80_sparse_mla import (\n"
            "            quant_to_nope_fp8_rope_bf16_pack_sm80,\n"
            "        )\n"
            "        return quant_to_nope_fp8_rope_bf16_pack_sm80(k_bf16)\n"
        ),
    ),
    PatchEntry(
        name="dsv4_dequant_k_cache_sm80",
        rel_path="kernels/ops/attention/dsv4/dequant_k_cache.py",
        marker="XTS_A100_SM80_DEQUANT_KCACHE",
        old=(
            "    layout = KVLayout.parse(layout)\n"
            "    if layout is not KVLayout.V4:\n"
        ),
        new=(
            "    # XTS_A100_SM80_DEQUANT_KCACHE\n"
            "    layout = KVLayout.parse(layout)\n"
            "    if (\n"
            "        layout is KVLayout.V4\n"
            "        and quant_k_cache.is_cuda\n"
            "        and torch.cuda.get_device_capability(quant_k_cache.device)[0] < 9\n"
            "    ):\n"
            "        from sglang.kernels.ops.attention.sm80_sparse_mla import (\n"
            "            dequantize_k_cache_paged_sm80,\n"
            "        )\n"
            "        return dequantize_k_cache_paged_sm80(\n"
            "            quant_k_cache, page_table_1_flattened, page_size, out=out, layout=layout\n"
            "        )\n"
            "    if layout is not KVLayout.V4:\n"
        ),
    ),
    PatchEntry(
        name="dsv4_set_k_and_s_sm80",
        rel_path="kernels/ops/attention/dsv4/index_buf_accessor.py",
        marker="XTS_A100_SM80_SET_KS_DSV4",
        old=(
            "def _set_k_and_s_triton(\n"
            "    buf: torch.Tensor,\n"
            "    loc: torch.Tensor,\n"
            "    nope_fp8_rope_bf16_pack: NopeFp8RopeBf16Pack,\n"
            "    page_size: int,\n"
            "):\n"
        ),
        new=(
            "def _set_k_and_s_triton(\n"
            "    buf: torch.Tensor,\n"
            "    loc: torch.Tensor,\n"
            "    nope_fp8_rope_bf16_pack: NopeFp8RopeBf16Pack,\n"
            "    page_size: int,\n"
            "):\n"
            "    # XTS_A100_SM80_SET_KS_DSV4\n"
            "    if buf.is_cuda and torch.cuda.get_device_capability(buf.device)[0] < 9:\n"
            "        from sglang.kernels.ops.attention.sm80_sparse_mla import set_k_and_s_dsv4_sm80\n"
            "        return set_k_and_s_dsv4_sm80(buf, loc, nope_fp8_rope_bf16_pack, page_size)\n"
        ),
    ),
    PatchEntry(
        name="dsa_set_k_and_s_sm80",
        rel_path="kernels/ops/attention/dsa/index_buf_accessor.py",
        marker="XTS_A100_SM80_SET_KS_DSA",
        old=(
            "def _set_k_and_s_triton(\n"
            "    buf: torch.Tensor,\n"
            "    loc: torch.Tensor,\n"
            "    index_k: torch.Tensor,\n"
            "    index_k_scale: torch.Tensor,\n"
            "    page_size: int,\n"
            "):\n"
        ),
        new=(
            "def _set_k_and_s_triton(\n"
            "    buf: torch.Tensor,\n"
            "    loc: torch.Tensor,\n"
            "    index_k: torch.Tensor,\n"
            "    index_k_scale: torch.Tensor,\n"
            "    page_size: int,\n"
            "):\n"
            "    # XTS_A100_SM80_SET_KS_DSA\n"
            "    if buf.is_cuda and torch.cuda.get_device_capability(buf.device)[0] < 9:\n"
            "        from sglang.kernels.ops.attention.sm80_sparse_mla import set_k_and_s_dsa_sm80\n"
            "        return set_k_and_s_dsa_sm80(buf, loc, index_k, index_k_scale, page_size)\n"
        ),
    ),
    # Patch 8: model_runner preallocate Tile-Ring before alloc_memory_pool
    PatchEntry(
        name="model_runner_prealloc_tile_ring",
        rel_path="srt/model_executor/model_runner.py",
        marker="XTS_A100_PREALLOC_TILE_RING",
        old=(
            "        self.load_model()\n"
            "        prepare_moe_topk(model=self.model, model_config=self.model_config)\n"
        ),
        new=(
            "        self.load_model()\n"
            "        prepare_moe_topk(model=self.model, model_config=self.model_config)\n"
            "        # XTS_A100_PREALLOC_TILE_RING\n"
            "        from sglang.srt.layers.moe.cuda_hybrid_moe import (\n"
            "            is_enabled as _xts_moe_enabled,\n"
            "            prealloc_tile_ring_from_model as _xts_prealloc_ring,\n"
            "        )\n"
            "        if _xts_moe_enabled():\n"
            "            _xts_prealloc_ring(self.model)\n"
        ),
    ),
    # Patch 9: Engram gather SM80 (no tl.float8e4nv in Triton)
    PatchEntry(
        name="engram_gather_sm80",
        rel_path="kernels/ops/embeddings/engram_gather.py",
        marker="XTS_A100_SM80_ENGRAM_GATHER",
        old=(
            "    n = ids.numel()\n"
            "    if n:\n"
            "        _engram_gather_kernel[(n,)](\n"
        ),
        new=(
            "    # XTS_A100_SM80_ENGRAM_GATHER\n"
            "    if ids.is_cuda and torch.cuda.get_device_capability(ids.device)[0] < 9:\n"
            "        from sglang.kernels.ops.attention.sm80_sparse_mla import engram_gather_sm80\n"
            "        return engram_gather_sm80(\n"
            "            weight_ptr, scale_ptr, ids, out, dim, block_size, row_lo=row_lo, row_hi=row_hi\n"
            "        )\n"
            "    n = ids.numel()\n"
            "    if n:\n"
            "        _engram_gather_kernel[(n,)](\n"
        ),
    ),
    # Patch 10: Interleave Engram host table across all online NUMA nodes before first-touch
    # so 8-NUMA NPS=4 hosts (~192 GiB/node) never fill a single node and trigger MPOL_BIND OOM.
    PatchEntry(
        name="engram_host_table_numa_interleave",
        rel_path="srt/layers/engram.py",
        marker="XTS_A100_ENGRAM_NUMA_INTERLEAVE",
        old=(
            "        # Advisory before the first touch: pages are allocated huge at fault time.\n"
            "        self.mm.madvise(mmap.MADV_HUGEPAGE)\n"
            "        self.bytes = torch.frombuffer(self.mm, dtype=torch.uint8)\n"
        ),
        new=(
            "        # Advisory before the first touch: pages are allocated huge at fault time.\n"
            "        self.mm.madvise(mmap.MADV_HUGEPAGE)\n"
            "        self.bytes = torch.frombuffer(self.mm, dtype=torch.uint8)\n"
            "        # XTS_A100_ENGRAM_NUMA_INTERLEAVE\n"
            "        try:\n"
            "            with open('/sys/devices/system/node/online', 'r') as _nf:\n"
            "                _online_str = _nf.read().strip()\n"
            "            _nodes = []\n"
            "            for _part in _online_str.split(','):\n"
            "                if '-' in _part:\n"
            "                    _a, _b = _part.split('-', 1)\n"
            "                    _nodes.extend(range(int(_a), int(_b) + 1))\n"
            "                elif _part:\n"
            "                    _nodes.append(int(_part))\n"
            "            _nodes = [n for n in _nodes if 0 <= n < 64]\n"
            "            if len(_nodes) > 1:\n"
            "                _mask = 0\n"
            "                for _n in _nodes:\n"
            "                    _mask |= 1 << _n\n"
            "                _maxnode = max(_nodes) + 2\n"
            "                _nodemask = ctypes.c_ulong(_mask)\n"
            "                _libc = ctypes.CDLL(None, use_errno=True)\n"
            "                _libc.syscall.restype = ctypes.c_long\n"
            "                _rc = _libc.syscall(\n"
            "                    ctypes.c_long(237),\n"
            "                    ctypes.c_void_p(self.bytes.data_ptr()),\n"
            "                    ctypes.c_size_t(nbytes),\n"
            "                    ctypes.c_int(3),\n"
            "                    ctypes.byref(_nodemask),\n"
            "                    ctypes.c_ulong(_maxnode),\n"
            "                    ctypes.c_uint(0),\n"
            "                )\n"
            "                if _rc == 0:\n"
            "                    logger.info(\n"
            "                        'engram host table: mbind(MPOL_INTERLEAVE) nodes=%s (%.1f GiB)',\n"
            "                        _online_str,\n"
            "                        nbytes / (1024**3),\n"
            "                    )\n"
            "                else:\n"
            "                    logger.warning(\n"
            "                        'engram host table: mbind(MPOL_INTERLEAVE) failed errno=%d',\n"
            "                        ctypes.get_errno(),\n"
            "                    )\n"
            "        except Exception as _e:\n"
            "            logger.warning('engram host table: NUMA interleave skipped: %s', _e)\n"
        ),
    ),
    # Patch 11: Avoid Triton tl.float8e4nv in rope_tail_fake_quant_fp4(compressed_kv=True) on SM80;
    # fall back cleanly to rope_tail + torch fake_quant_compressed_kv on pre-SM89 GPUs.
    PatchEntry(
        name="dsv41_sparse_rope_fq4_sm80",
        rel_path="srt/layers/attention/dsv4/dsv41_sparse.py",
        marker="XTS_A100_SM80_ROPE_FQ4",
        old=(
            "def _rope_fq4(x, freqs, rope_dim, *, compressed_kv=False):\n"
            "    if x.is_cuda and torch.version.cuda is not None and x.dtype == torch.bfloat16:\n"
        ),
        new=(
            "def _rope_fq4(x, freqs, rope_dim, *, compressed_kv=False):\n"
            "    # XTS_A100_SM80_ROPE_FQ4\n"
            "    if (\n"
            "        x.is_cuda\n"
            "        and torch.version.cuda is not None\n"
            "        and x.dtype == torch.bfloat16\n"
            "        and (not compressed_kv or torch.cuda.get_device_capability(x.device)[0] >= 9)\n"
            "    ):\n"
        ),
    ),
    # Patch 12: Add hc_hidden_size=20480 (ds41f: 4 x 5120) support to TileLang mhc_pre split-k.
    PatchEntry(
        name="mhc_pre_splitk_20480",
        rel_path="kernels/ops/layernorm/mhc.py",
        marker="XTS_A100_MHC_PRE_20480",
        old=(
            "            elif hc_hidden_size == 28672:\n"
            "                hidden_block = 128\n"
            "            else:\n"
            "                raise NotImplementedError(\n"
            '                    f"mhc_pre splitk kernel only supports hc_hidden_size in {{16384, 28672}}, "\n'
            '                    f"got {hc_hidden_size}"\n'
            "                )\n"
        ),
        new=(
            "            elif hc_hidden_size == 28672:\n"
            "                hidden_block = 128\n"
            "            elif hc_hidden_size == 20480:  # XTS_A100_MHC_PRE_20480\n"
            "                hidden_block = 128 if (20480 // n_splits_pre) % 128 == 0 else 64\n"
            "            else:\n"
            "                raise NotImplementedError(\n"
            '                    f"mhc_pre splitk kernel only supports hc_hidden_size in {{16384, 20480, 28672}}, "\n'
            '                    f"got {hc_hidden_size}"\n'
            "                )\n"
        ),
    ),
    # Patch 13: Enable mhc_post_split_h on SM80 (15x faster than hc_post_torch_impl).
    PatchEntry(
        name="dsv4_hc_post_split_h_sm80",
        rel_path="srt/models/deepseek_v4.py",
        marker="XTS_A100_MHC_POST_SPLIT_H_SM80",
        old=(
            "        if (\n"
            "            _is_cuda\n"
            "            and get_platform().is_blackwell\n"
            "            and self.hc_pre_from_prev_sublayer\n"
            "            and self.hc_mult == 4\n"
        ),
        new=(
            "        if (  # XTS_A100_MHC_POST_SPLIT_H_SM80\n"
            "            _is_cuda\n"
            "            and (get_platform().is_blackwell or torch.cuda.get_device_capability(x.device)[0] >= 8)\n"
            "            and self.hc_pre_from_prev_sublayer\n"
            "            and self.hc_mult == 4\n"
        ),
    ),
    # Patch 14: Enable fused hc_combine_norm kernel on SM80.
    PatchEntry(
        name="dsv4_hc_combine_norm_sm80",
        rel_path="srt/models/deepseek_v4.py",
        marker="XTS_A100_HC_COMBINE_NORM_SM80",
        old=(
            "            if (\n"
            "                x.is_cuda\n"
            "                and get_platform().is_blackwell\n"
            "                and (\n"
            "                    0 < x.shape[0] <= 96\n"
        ),
        new=(
            "            if (  # XTS_A100_HC_COMBINE_NORM_SM80\n"
            "                x.is_cuda\n"
            "                and (get_platform().is_blackwell or torch.cuda.get_device_capability(x.device)[0] >= 8)\n"
            "                and (\n"
            "                    0 < x.shape[0] <= 96\n"
        ),
    ),
    # Patch 14b: Keep Blackwell-only mxfp8 scale writer off on SM80 even if quantize=True.
    PatchEntry(
        name="dsv4_hc_combine_norm_mxfp8_guard",
        rel_path="srt/models/deepseek_v4.py",
        marker="XTS_A100_HC_COMBINE_MXFP8_GUARD",
        old=(
            "                # The fused scale writer supports the small decode/verify tile only.\n"
            "                if quantize and x.shape[0] <= 8:\n"
        ),
        new=(
            "                # The fused scale writer supports the small decode/verify tile only.\n"
            "                # XTS_A100_HC_COMBINE_MXFP8_GUARD\n"
            "                if quantize and x.shape[0] <= 8 and get_platform().is_blackwell:\n"
        ),
    ),
    # Patch 15: Enable fused hc_mix_stats_sinkhorn (and stats_stream overlap) on SM80.
    PatchEntry(
        name="dsv4_hc_mix_stats_sinkhorn_sm80",
        rel_path="srt/models/deepseek_v4.py",
        marker="XTS_A100_HC_MIX_STATS_SM80",
        old=(
            "        if (\n"
            "            x.is_cuda\n"
            "            and torch.version.cuda is not None\n"
            "            and (\n"
            "                get_platform().is_blackwell\n"
            "                or (get_platform().is_sm90 and x.shape[0] == 1)\n"
            "            )\n"
            "            and x.dtype == torch.bfloat16\n"
        ),
        new=(
            "        if (  # XTS_A100_HC_MIX_STATS_SM80\n"
            "            x.is_cuda\n"
            "            and torch.version.cuda is not None\n"
            "            and (\n"
            "                get_platform().is_blackwell\n"
            "                or (get_platform().is_sm90 and x.shape[0] == 1)\n"
            "                or torch.cuda.get_device_capability(x.device)[0] == 8\n"
            "            )\n"
            "            and x.dtype == torch.bfloat16\n"
        ),
    ),
    # Patch 16: Enable fused _hc_post_with_combine (mhc_post_combine & mhc_post_combine_norm_prefill) on SM80.
    PatchEntry(
        name="dsv4_hc_post_combine_prefill_sm80",
        rel_path="srt/models/deepseek_v4.py",
        marker="XTS_A100_MHC_POST_COMBINE_SM80",
        old=(
            "        if (\n"
            '            self.config.model_type == "deepseek_v41"\n'
            "            and x.is_cuda\n"
            "            and get_platform().is_blackwell\n"
            "            and (\n"
        ),
        new=(
            "        if (  # XTS_A100_MHC_POST_COMBINE_SM80\n"
            '            self.config.model_type == "deepseek_v41"\n'
            "            and x.is_cuda\n"
            "            and (get_platform().is_blackwell or torch.cuda.get_device_capability(x.device)[0] >= 8)\n"
            "            and (\n"
        ),
    ),
    # Patch 17a: Support BS-adaptive compact verify in DSparkVerifyPlanner.__init__ without confidence head.
    PatchEntry(
        name="dspark_planner_init_adaptive",
        rel_path="srt/speculative/dspark_components/dspark_planner.py",
        marker="XTS_DSPARK_ADAPTIVE_INIT",
        old=(
            "        self._ragged_verify_mode = read_ragged_verify_mode()\n"
            "        self._schedule_cfg = DSparkScheduleConfig(gamma=self.gamma)\n"
            "        self._budget_planner: Optional[HostConfidenceBudgetPlanner] = None\n"
            "        self._dynamic_graph_tier = False\n"
            "        self._dp_tier_gather_enabled = False\n"
            "        self._is_verify_all = True\n"
            "        self._uniform_layout_cache: dict = {}\n"
            "        if self._ragged_verify_mode is not RaggedVerifyMode.STATIC:\n"
            "            if self._confidence_head is None:\n"
        ),
        new=(
            "        self._tp_rank = int(tp_rank)  # XTS_DSPARK_ADAPTIVE_INIT\n"
            "        self._ragged_verify_mode = read_ragged_verify_mode()\n"
            "        self._schedule_cfg = DSparkScheduleConfig(gamma=self.gamma)\n"
            "        self._budget_planner: Optional[HostConfidenceBudgetPlanner] = None\n"
            "        self._dynamic_graph_tier = False\n"
            "        self._dp_tier_gather_enabled = False\n"
            "        self._is_verify_all = True\n"
            "        self._uniform_layout_cache: dict = {}\n"
            "        from sglang.srt.speculative.dspark_components.dspark_adaptive import get_adaptive_dspark_policy\n"
            "        self._adaptive_policy = get_adaptive_dspark_policy()\n"
            "        if self._ragged_verify_mode is RaggedVerifyMode.COMPACT and self._adaptive_policy is not None:\n"
            "            if tp_rank == 0:\n"
            '                logger.info(\n'
            '                    "DSpark BS-adaptive compact verify enabled (%s).",\n'
            "                    self._adaptive_policy.config_path,\n"
            "                )\n"
            "        elif self._ragged_verify_mode is not RaggedVerifyMode.STATIC:\n"
            "            if self._confidence_head is None:\n"
        ),
    ),
    # Patch 17b: Add DSparkVerifyPlanner.select_adaptive helper.
    PatchEntry(
        name="dspark_planner_select_adaptive",
        rel_path="srt/speculative/dspark_components/dspark_planner.py",
        marker="XTS_DSPARK_ADAPTIVE_SELECT",
        old=(
            "    def should_run_compact(self, *, layout: Optional[RaggedVerifyLayout]) -> bool:\n"
            "        return (\n"
            "            self._ragged_verify_mode is RaggedVerifyMode.COMPACT and layout is not None\n"
            "        )\n"
        ),
        new=(
            "    def should_run_compact(self, *, layout: Optional[RaggedVerifyLayout]) -> bool:\n"
            "        return (\n"
            "            self._ragged_verify_mode is RaggedVerifyMode.COMPACT and layout is not None\n"
            "        )\n\n"
            "    def select_adaptive(self, bs: int):  # XTS_DSPARK_ADAPTIVE_SELECT\n"
            "        if self._adaptive_policy is None or self._ragged_verify_mode is not RaggedVerifyMode.COMPACT:\n"
            "            return None\n"
            "        return self._adaptive_policy.select(int(bs), self.verify_num_draft_tokens, tp_rank=self._tp_rank)\n"
        ),
    ),
    # Patch 17c: Schedule cached BS-adaptive uniform RaggedVerifyLayout when enabled.
    PatchEntry(
        name="dspark_planner_schedule_layout_adaptive",
        rel_path="srt/speculative/dspark_components/dspark_planner.py",
        marker="XTS_DSPARK_ADAPTIVE_LAYOUT",
        old=(
            "        if self._ragged_verify_mode is RaggedVerifyMode.STATIC:\n"
            "            return None\n"
            "        if self._is_verify_all and self._ragged_verify_mode is RaggedVerifyMode.COMPACT:\n"
        ),
        new=(
            "        if self._ragged_verify_mode is RaggedVerifyMode.STATIC:\n"
            "            return None\n"
            "        adaptive_dec = self.select_adaptive(int(req_pool_indices.shape[0]))  # XTS_DSPARK_ADAPTIVE_LAYOUT\n"
            "        if adaptive_dec is not None and self._ragged_verify_mode is RaggedVerifyMode.COMPACT:\n"
            "            bs_a = int(req_pool_indices.shape[0])\n"
            "            k_a = int(adaptive_dec.verify_tokens_per_req)\n"
            "            key_a = (bs_a, k_a, global_num_reqs)\n"
            "            if key_a not in self._uniform_layout_cache:\n"
            "                cap_tokens = ragged_capture_num_tokens(model_runner=self.model_runner)\n"
            "                max_slots = ragged_capture_max_slots(model_runner=self.model_runner)\n"
            "                total_a = bs_a * k_a\n"
            "                if cap_tokens is not None and (max_slots is None or bs_a <= max_slots) and total_a <= cap_tokens[-1]:\n"
            "                    grid_a = cap_tokens\n"
            "                    floor_a = min(cap_tokens[-1], (global_num_reqs or bs_a) * k_a)\n"
            "                else:\n"
            "                    grid_a = [total_a]\n"
            "                    floor_a = 0\n"
            "                self._uniform_layout_cache[key_a] = RaggedVerifyLayout.from_verify_lens(\n"
            "                    verify_lens_cpu=[k_a] * bs_a,\n"
            "                    device=device,\n"
            "                    grid=grid_a,\n"
            "                    graph_num_tokens_floor=floor_a,\n"
            "                )\n"
            "            return self._uniform_layout_cache[key_a]\n"
            "        if self._is_verify_all and self._ragged_verify_mode is RaggedVerifyMode.COMPACT:\n"
        ),
    ),
    # Patch 17d: Apply pure-GPU confidence survival truncation on adaptive compact verify layouts.
    PatchEntry(
        name="dspark_planner_confidence_truncate_adaptive",
        rel_path="srt/speculative/dspark_components/dspark_planner.py",
        marker="XTS_DSPARK_CONFIDENCE_TRUNCATE_ADAPTIVE",
        old=(
            "            return self._uniform_layout_cache[key_a]\n"
        ),
        new=(
            "            from sglang.srt.speculative.dspark_components.dspark_adaptive import maybe_truncate_compact_layout  # XTS_DSPARK_CONFIDENCE_TRUNCATE_ADAPTIVE\n"
            "            return maybe_truncate_compact_layout(\n"
            "                self._uniform_layout_cache[key_a],\n"
            "                confidence,\n"
            "                verify_num_draft_tokens=self.verify_num_draft_tokens,\n"
            "                tp_sync=getattr(self, \"_tp_sync\", None),\n"
            "                bypass_draft=bool(adaptive_dec.bypass_draft),\n"
            "                min_verify_len=int(getattr(self._schedule_cfg, \"min_verify_len\", 1)),\n"
            "                tp_rank=self._tp_rank,\n"
            "            )\n"
        ),
    ),
    # Patch 17e: Apply pure-GPU confidence survival truncation on native compact verify layouts.
    PatchEntry(
        name="dspark_planner_confidence_truncate_native",
        rel_path="srt/speculative/dspark_components/dspark_planner.py",
        marker="XTS_DSPARK_CONFIDENCE_TRUNCATE_NATIVE",
        old=(
            "            return RaggedVerifyLayout.from_verify_lens_device(\n"
            "                verify_lens=verify_lens, graph_num_tokens=graph_num_tokens\n"
            "            )\n"
        ),
        new=(
            "            from sglang.srt.speculative.dspark_components.dspark_adaptive import maybe_truncate_compact_layout  # XTS_DSPARK_CONFIDENCE_TRUNCATE_NATIVE\n"
            "            return maybe_truncate_compact_layout(\n"
            "                RaggedVerifyLayout.from_verify_lens_device(\n"
            "                    verify_lens=verify_lens, graph_num_tokens=graph_num_tokens\n"
            "                ),\n"
            "                confidence,\n"
            "                verify_num_draft_tokens=self.verify_num_draft_tokens,\n"
            "                tp_sync=getattr(self, \"_tp_sync\", None),\n"
            "                bypass_draft=False,\n"
            "                min_verify_len=int(getattr(self._schedule_cfg, \"min_verify_len\", 1)),\n"
            "                tp_rank=getattr(self, \"_tp_rank\", 0),\n"
            "            )\n"
        ),
    ),
    # Patch 17f: Skip 40-layer routed MoE on dropped/padded rows inside compact verify CUDA graphs.
    PatchEntry(
        name="dspark_verify_compact_active_flags",
        rel_path="srt/speculative/dspark_components/dspark_verify.py",
        marker="XTS_DSPARK_COMPACT_ACTIVE_FLAGS",
        old=(
            "        if self.verify_epilogue is not None:\n"
            "            self.verify_epilogue.begin_step(layout.verify_lens, armed=inject_gate)\n"
            "        target_verify = self._run_ragged(\n"
            "            batch=batch,\n"
            "            layout=layout,\n"
            "            ragged_window=ragged_window,\n"
            "            sampling_info=sampling_info,\n"
            "        )\n"
        ),
        new=(
            "        if self.verify_epilogue is not None:\n"
            "            self.verify_epilogue.begin_step(layout.verify_lens, armed=inject_gate)\n"
            "        _xts_flags = None  # XTS_DSPARK_COMPACT_ACTIVE_FLAGS\n"
            "        _xts_tier = int(layout.graph_num_tokens)\n"
            "        if _xts_tier > 0 and (\n"
            "            layout.total_verify_tokens is None or layout.total_verify_tokens < _xts_tier\n"
            "        ):\n"
            "            from sglang.srt.layers.moe.cuda_hybrid_moe import (\n"
            "                mask_active_token_flags as _xts_mask_flags,\n"
            "                reset_active_token_flags as _xts_reset_flags,\n"
            "            )\n"
            "            _xts_flags = _xts_mask_flags(layout.qo_indptr_device[-1], _xts_tier)\n"
            "        try:\n"
            "            target_verify = self._run_ragged(\n"
            "                batch=batch,\n"
            "                layout=layout,\n"
            "                ragged_window=ragged_window,\n"
            "                sampling_info=sampling_info,\n"
            "            )\n"
            "        finally:\n"
            "            if _xts_flags is not None:\n"
            "                _xts_reset_flags(_xts_flags, _xts_tier)\n"
        ),
    ),
    # Patch 18: Skip draft model forward when BS-adaptive policy triggers bypass_draft=True.
    PatchEntry(
        name="dspark_worker_v2_bypass_draft",
        rel_path="srt/speculative/dspark_components/dspark_worker_v2.py",
        marker="XTS_DSPARK_ADAPTIVE_BYPASS_DRAFT_V2",
        old=(
            "        sampling_info = batch.sampling_info\n"
            "        with self._draft_context(), self._observers.segment(InfoSegment.DRAFT):\n"
            "            proposal = self._proposer.propose(\n"
            "                batch=batch,\n"
            "                draft_input=draft_input,\n"
            "                verify_window=verify_window,\n"
            "                bs=bs,\n"
            "                device=device,\n"
            "                target_model=target_model,\n"
            "                sampling_info=sampling_info,\n"
            "            )\n"
        ),
        new=(
            "        sampling_info = batch.sampling_info\n"
            "        adaptive_dec = self._verify_planner.select_adaptive(bs)  # XTS_DSPARK_ADAPTIVE_BYPASS_DRAFT_V2\n"
            "        if adaptive_dec is not None and adaptive_dec.bypass_draft:\n"
            "            from sglang.srt.speculative.dspark_components.dspark_draft import (\n"
            "                DraftBlockResult,\n"
            "                DraftProposal,\n"
            "                resolve_greedy_mask,\n"
            "            )\n"
            "            greedy_mask = resolve_greedy_mask(bs=bs, sampling_info=sampling_info, device=device)\n"
            "            if sampling_info is None:\n"
            "                temperatures = torch.ones(bs, dtype=torch.float32, device=device)\n"
            "            else:\n"
            "                temperatures = sampling_info.temperatures.view(-1).to(torch.float32).clamp_min(1e-5)\n"
            "            draft_block_ids_b = torch.zeros((bs, self.gamma), dtype=torch.int64, device=device)\n"
            "            draft_block_ids_b[:, 0].copy_(draft_input.bonus_tokens.view(-1))\n"
            "            draft_block_b = DraftBlockResult(\n"
            "                draft_tokens=torch.zeros((bs, self.gamma), dtype=torch.int64, device=device),\n"
            "                corrected_logits=None,\n"
            "                greedy_mask=greedy_mask,\n"
            "                temperatures=temperatures,\n"
            "            )\n"
            "            proposal = DraftProposal(\n"
            "                draft_block_ids=draft_block_ids_b,\n"
            "                draft_block=draft_block_b,\n"
            "                draft_hidden=None,\n"
            "                confidence=None,\n"
            "                confidence_tap=None,\n"
            "                folded=False,\n"
            "            )\n"
        "        else:\n"
            "            with self._draft_context(), self._observers.segment(InfoSegment.DRAFT):\n"
            "                proposal = self._proposer.propose(\n"
            "                    batch=batch,\n"
            "                    draft_input=draft_input,\n"
            "                    verify_window=verify_window,\n"
            "                    bs=bs,\n"
            "                    device=device,\n"
            "                    target_model=target_model,\n"
            "                    sampling_info=sampling_info,\n"
            "                )\n"
        ),
    ),
    # Patch 19: Handle bypass-draft non-greedy sampling when draft_block.corrected_logits is None.
    PatchEntry(
        name="dspark_verify_bypass_sampling",
        rel_path="srt/speculative/dspark_components/dspark_verify.py",
        marker="XTS_DSPARK_ADAPTIVE_BYPASS_SAMPLING_V2",
        old=(
            "    bs, gamma_rows, vocab = draft_block.corrected_logits.shape\n"
        ),
        new=(
            "    if draft_block.corrected_logits is None:  # XTS_DSPARK_ADAPTIVE_BYPASS_SAMPLING_V2\n"
            "        bs = int(candidates.shape[0])\n"
            "        anchor_logits = target_logits.view(bs, verify_num_draft_tokens, -1)[:, 0, :].contiguous()\n"
            "        if sampling_info is not None and (\n"
            "            getattr(sampling_info, \"need_top_k_sampling\", False)\n"
            "            or getattr(sampling_info, \"need_top_p_sampling\", False)\n"
            "        ):\n"
            "            from sglang.srt.speculative.dflash_utils import build_dflash_verify_target_probs\n"
            "            probs = build_dflash_verify_target_probs(\n"
            "                next_token_logits=anchor_logits,\n"
            "                sampling_info=sampling_info,\n"
            "                draft_token_num=1,\n"
            "                bs=bs,\n"
            "                max_top_k=getattr(draft_input, \"max_top_k\", None),\n"
            "                uniform_top_k_value=getattr(draft_input, \"uniform_top_k_value\", None),\n"
            "            ).view(bs, -1)\n"
            "        else:\n"
            "            temps = draft_block.temperatures.view(-1).to(torch.float32).clamp_min(1e-5)\n"
            "            probs = SoftmaxTemp.execute(\n"
            "                logits=anchor_logits,\n"
            "                temperatures=temps,\n"
            "                rows_per_request=1,\n"
            "            )\n"
            "        argmax_tok = torch.argmax(anchor_logits, dim=-1).to(torch.int64)\n"
            "        sampled_tok = torch.multinomial(probs, num_samples=1).squeeze(-1).to(torch.int64)\n"
            "        bonus = torch.where(greedy_mask.bool(), argmax_tok, sampled_tok).to(torch.int64)\n"
            "        zero_len = torch.zeros((bs,), dtype=torch.int32, device=target_logits.device)\n"
            "        zero_trim = torch.zeros((bs,), dtype=torch.int32, device=target_logits.device)\n"
            "        return zero_len, bonus, zero_trim\n"
            "    bs, gamma_rows, vocab = draft_block.corrected_logits.shape\n"
        ),
    ),
    # Patch 20: Merge adaptive DSPARK compact capture tiers into decode_cuda_graph_runner.
    PatchEntry(
        name="cuda_graph_runner_adaptive_tiers",
        rel_path="srt/model_executor/runner/decode_cuda_graph_runner.py",
        marker="XTS_DSPARK_ADAPTIVE_TIERS",
        old=(
            "    def _build_ragged_verify_token_buckets(self) -> list[int]:\n"
            "        buckets = sorted({bs * self.captured_req_width for bs in self.capture_bs})\n"
            '        assert buckets and buckets[0] > 0, f"{buckets=}"\n'
            "        return buckets\n"
        ),
        new=(
            "    def _build_ragged_verify_token_buckets(self) -> list[int]:\n"
            "        buckets = {bs * self.captured_req_width for bs in self.capture_bs}\n"
            "        # XTS_DSPARK_ADAPTIVE_TIERS\n"
            "        from sglang.srt.speculative.dspark_components.dspark_adaptive import get_adaptive_dspark_policy\n"
            "        policy = get_adaptive_dspark_policy()\n"
            "        if policy is not None:\n"
            "            buckets.update(policy.extra_capture_token_tiers(max_tokens=max(buckets)))\n"
            "        out = sorted(buckets)\n"
            '        assert out and out[0] > 0, f"{out=}"\n'
            "        return out\n"
        ),
    ),
    # Patch 21: Disable confidence relay when BS-adaptive compact DSPARK runs without confidence head.
    PatchEntry(
        name="overlap_utils_no_confidence_relay_adaptive",
        rel_path="srt/managers/overlap_utils.py",
        marker="XTS_DSPARK_NO_RELAY_ADAPTIVE",
        old=(
            "    algo = SpeculativeAlgorithm.from_string(get_spec().speculative_algorithm)\n"
            "    if not algo.is_dspark():\n"
            "        return False\n"
            "    return read_ragged_verify_mode() is not RaggedVerifyMode.STATIC\n"
        ),
        new=(
            "    algo = SpeculativeAlgorithm.from_string(get_spec().speculative_algorithm)\n"
            "    if not algo.is_dspark():\n"
            "        return False\n"
            "    import os  # XTS_DSPARK_NO_RELAY_ADAPTIVE\n"
            '    raw_cfg = os.environ.get("XTS_DSPARK_ADAPTIVE_CONFIG", "").strip().lower()\n'
            '    if raw_cfg and raw_cfg not in ("0", "off", "false", "none"):\n'
            "        return False\n"
            "    return read_ragged_verify_mode() is not RaggedVerifyMode.STATIC\n"
        ),
    ),
    # Patch 21a: Layer pure-GPU lossless Context Recall onto DSpark draft proposals.
    PatchEntry(
        name="dspark_worker_v2_context_recall",
        rel_path="srt/speculative/dspark_components/dspark_worker_v2.py",
        marker="XTS_DSPARK_CONTEXT_RECALL",
        old=(
            "        confidence = proposal.confidence\n"
            "        if confidence is None:\n"
            "            confidence = self._verify_planner.compute_confidence_tensor(\n"
            "                draft_hidden=proposal.draft_hidden,\n"
            "                anchor_tokens=draft_block_ids[:, 0],\n"
            "                draft_tokens=draft_tokens,\n"
            "                confidence_tap=proposal.confidence_tap,\n"
            "            )\n"
            "\n"
            "        verify_token_budget = self._verify_planner.resolve_verify_token_budget(\n"
        ),
        new=(
            "        confidence = proposal.confidence\n"
            "        if confidence is None:\n"
            "            confidence = self._verify_planner.compute_confidence_tensor(\n"
            "                draft_hidden=proposal.draft_hidden,\n"
            "                anchor_tokens=draft_block_ids[:, 0],\n"
            "                draft_tokens=draft_tokens,\n"
            "                confidence_tap=proposal.confidence_tap,\n"
            "            )\n"
            "        from sglang.srt.speculative.dspark_components.dspark_recall import (  # XTS_DSPARK_CONTEXT_RECALL\n"
            "            DsparkContextRecall as _XtsDsparkRecall,\n"
            "            is_dspark_recall_enabled as _xts_recall_enabled,\n"
            "        )\n"
            "        if _xts_recall_enabled():\n"
            "            if getattr(self, \"_xts_recall\", None) is None:\n"
            "                self._xts_recall = _XtsDsparkRecall(\n"
            "                    gamma=self.gamma,\n"
            "                    device=draft_tokens.device,\n"
            "                    tp_rank=self.model_runner.tp_rank,\n"
            "                )\n"
            "            confidence = self._xts_recall.apply_proposal_override(\n"
            "                batch=batch,\n"
            "                draft_block_ids=draft_block_ids,\n"
            "                draft_tokens=draft_tokens,\n"
            "                confidence=confidence,\n"
            "                corrected_logits=draft_block.corrected_logits,\n"
            "                verify_epilogue=self._verify_executor.verify_epilogue,\n"
            "                bypass_draft=bool(locals().get(\"adaptive_dec\") is not None and adaptive_dec.bypass_draft),\n"
            "            )\n"
            "\n"
            "        verify_token_budget = self._verify_planner.resolve_verify_token_budget(\n"
        ),
    ),
    # Patch 21b: Advance DSpark Recall rolling GPU window & poll decode hot-expert pools after verify.
    PatchEntry(
        name="dspark_worker_v2_post_verify_hooks",
        rel_path="srt/speculative/dspark_components/dspark_worker_v2.py",
        marker="XTS_DSPARK_POST_VERIFY_HOOKS",
        old=(
            "        self.model_runner.ngram_embedding_manager.update_after_verify(\n"
            "            verify_ids_2d=verify_ids_2d,\n"
            "            req_pool_indices=batch.req_pool_indices,\n"
            "            commit_lens=accept.commit_lens,\n"
            "        )\n"
            "        if batch.return_logprob:\n"
        ),
        new=(
            "        self.model_runner.ngram_embedding_manager.update_after_verify(\n"
            "            verify_ids_2d=verify_ids_2d,\n"
            "            req_pool_indices=batch.req_pool_indices,\n"
            "            commit_lens=accept.commit_lens,\n"
            "        )\n"
            "        if getattr(self, \"_xts_recall\", None) is not None:  # XTS_DSPARK_POST_VERIFY_HOOKS\n"
            "            self._xts_recall.update_after_verify(\n"
            "                verify_ids_2d=verify_ids_2d,\n"
            "                commit_lens=accept.commit_lens,\n"
            "            )\n"
            "        from sglang.srt.layers.moe.cuda_hybrid_moe import (\n"
            "            is_enabled as _xts_moe_enabled,\n"
            "            maybe_poll_decode_hot_pools as _xts_poll_hot_pools,\n"
            "        )\n"
            "        if _xts_moe_enabled():\n"
            "            _xts_poll_hot_pools(verify_ids_2d.device, tp_rank=self.model_runner.tp_rank)\n"
            "        if batch.return_logprob:\n"
        ),
    ),
    # Patch 22: Support RaggedVerifyMode.COMPACT in EngramHasher.forward (CUDA-Graph safe via qo_indptr_device).
    PatchEntry(
        name="engram_hasher_ragged_verify",
        rel_path="srt/layers/engram.py",
        marker="XTS_A100_ENGRAM_RAGGED_VERIFY",
        old=(
            "        elif mode.is_target_verify():\n"
            "            block = int(forward_batch.spec_info.draft_token_num)\n"
            "            assert num_tokens == bs * block, (\n"
            '                "engram target-verify expects one equal block per request, got "\n'
            '                f"{num_tokens} tokens for {bs} requests of {block}"\n'
            "            )\n"
            "            kmode = MODE_VERIFY\n"
            "            commit_rows = commit_last = None\n"
        ),
        new=(
            "        elif mode.is_target_verify():  # XTS_A100_ENGRAM_RAGGED_VERIFY\n"
            "            from sglang.srt.speculative.ragged_verify import resolve_ragged_verify_layout\n"
            "            ragged_layout = resolve_ragged_verify_layout(forward_batch) or getattr(\n"
            '                forward_batch, "ragged_verify_layout", None\n'
            "            )\n"
            "            if ragged_layout is not None:\n"
            '                qo_indptr = getattr(ragged_layout, "qo_indptr_device", None)\n'
            "                starts = (\n"
            "                    qo_indptr[:-1].to(torch.int64)\n"
            "                    if qo_indptr is not None\n"
            "                    else ragged_layout.extend_start_loc.to(torch.int64)\n"
            "                )\n"
            "                if starts.shape[0] != bs or bs == 0:\n"
            "                    raise ValueError(\n"
            '                        f"Engram ragged verification requires one start per request slot: "\n'
            '                        f"starts={starts.shape[0]} bs={bs}"\n'
            "                    )\n"
            "                row = (\n"
            "                    torch.searchsorted(\n"
            "                        starts,\n"
            "                        torch.arange(num_tokens, device=device, dtype=starts.dtype),\n"
            "                        right=True,\n"
            "                    )\n"
            "                    - 1\n"
            "                ).clamp(0, bs - 1)\n"
            "                num_real = num_tokens\n"
            "                block = 1\n"
            "                kmode = MODE_EXTEND\n"
            "                commit_rows = commit_last = None\n"
            "            else:\n"
            "                block = int(forward_batch.spec_info.draft_token_num)\n"
            "                assert num_tokens == bs * block, (\n"
            '                    "engram target-verify expects one equal block per request, got "\n'
            '                    f"{num_tokens} tokens for {bs} requests of {block}"\n'
            "                )\n"
            "                kmode = MODE_VERIFY\n"
            "                commit_rows = commit_last = None\n"
        ),
    ),
    # Patch 23: Support RaggedVerifyMode.COMPACT in dsv41_sparse.token_req_indices.
    PatchEntry(
        name="dsv41_sparse_token_req_indices_ragged",
        rel_path="srt/layers/attention/dsv4/dsv41_sparse.py",
        marker="XTS_A100_TOKEN_REQ_INDICES_RAGGED",
        old=(
            "    if forward_batch.forward_mode.is_target_verify():\n"
            "        return torch.repeat_interleave(\n"
            "            req, int(forward_batch.spec_info.draft_token_num), output_size=num_tokens\n"
            "        )\n"
        ),
        new=(
            "    if forward_batch.forward_mode.is_target_verify():  # XTS_A100_TOKEN_REQ_INDICES_RAGGED\n"
            "        from sglang.srt.speculative.ragged_verify import resolve_ragged_verify_layout\n"
            "        ragged_layout = resolve_ragged_verify_layout(forward_batch) or getattr(\n"
            '            forward_batch, "ragged_verify_layout", None\n'
            "        )\n"
            "        if ragged_layout is not None:\n"
            '            qo_indptr = getattr(ragged_layout, "qo_indptr_device", None)\n'
            "            starts = (\n"
            "                qo_indptr[:-1].to(torch.int64)\n"
            "                if qo_indptr is not None\n"
            "                else ragged_layout.extend_start_loc.to(torch.int64)\n"
            "            )\n"
            "            n_tok = int(forward_batch.positions.shape[0]) if num_tokens is None else int(num_tokens)\n"
            "            rows = (\n"
            "                torch.searchsorted(\n"
            "                    starts,\n"
            "                    torch.arange(n_tok, device=starts.device, dtype=starts.dtype),\n"
            "                    right=True,\n"
            "                )\n"
            "                - 1\n"
            "            ).clamp(0, req.shape[0] - 1)\n"
            "            return req[rows]\n"
            "        return torch.repeat_interleave(\n"
            "            req, int(forward_batch.spec_info.draft_token_num), output_size=num_tokens\n"
            "        )\n"
        ),
    ),
    # Patch 24: Multi-threaded O_DIRECT fast load for EngramEmbedding host tables (preserves hugepages & NUMA interleave).
    PatchEntry(
        name="engram_embedding_odirect_fast_load",
        rel_path="srt/layers/engram.py",
        marker="XTS_A100_ENGRAM_FAST_LOAD",
        old=(
            "    def __init__(self, num_embeddings: int, dim: int, layer_id: int):\n"
            "        super().__init__()\n"
            "        self.dim = dim\n"
            "        self.tp_size = get_parallel().tp_size\n"
            "        tp_rank = get_parallel().tp_rank\n"
            "        self.row_start = num_embeddings * tp_rank // self.tp_size\n"
            "        row_end = num_embeddings * (tp_rank + 1) // self.tp_size\n"
            "        self.rows = row_end - self.row_start\n"
            "        self.host_table: Optional[_HostTable] = None\n"
            "        if envs.SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE.get():\n"
            "            self._init_host_table(num_embeddings, dim, layer_id)\n"
            "        else:\n"
            "            self.weight = nn.Parameter(\n"
            "                torch.empty(self.rows, dim, dtype=torch.float8_e4m3fn),\n"
            "                requires_grad=False,\n"
            "            )\n"
            "            self.scale = nn.Parameter(\n"
            "                torch.empty(\n"
            "                    self.rows, dim // FP8_BLOCK_SIZE, dtype=torch.float8_e8m0fnu\n"
            "                ),\n"
            "                requires_grad=False,\n"
            "            )\n"
            "        self.weight.weight_loader = self._load_rows\n"
            "        self.scale.weight_loader = self._load_rows\n"
        ),
        new=(
            "    _FAST_INDEX_LOCK = None\n"
            "    _FAST_INDEX_CACHE: dict[str, dict[str, str]] = {}\n\n"
            "    def __init__(self, num_embeddings: int, dim: int, layer_id: int):  # XTS_A100_ENGRAM_FAST_LOAD\n"
            "        super().__init__()\n"
            "        self.layer_id = int(layer_id)\n"
            "        self.dim = dim\n"
            "        self.tp_size = get_parallel().tp_size\n"
            "        tp_rank = get_parallel().tp_rank\n"
            "        self.row_start = num_embeddings * tp_rank // self.tp_size\n"
            "        row_end = num_embeddings * (tp_rank + 1) // self.tp_size\n"
            "        self.rows = row_end - self.row_start\n"
            "        self.host_table: Optional[_HostTable] = None\n"
            "        if envs.SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE.get():\n"
            "            self._init_host_table(num_embeddings, dim, layer_id)\n"
            "        else:\n"
            "            self.weight = nn.Parameter(\n"
            "                torch.empty(self.rows, dim, dtype=torch.float8_e4m3fn),\n"
            "                requires_grad=False,\n"
            "            )\n"
            "            self.scale = nn.Parameter(\n"
            "                torch.empty(\n"
            "                    self.rows, dim // FP8_BLOCK_SIZE, dtype=torch.float8_e8m0fnu\n"
            "                ),\n"
            "                requires_grad=False,\n"
            "            )\n"
            '        self.weight._xts_engram_kind = "weight"\n'
            '        self.scale._xts_engram_kind = "scale"\n'
            "        self.weight.weight_loader = self._load_rows\n"
            "        self.scale.weight_loader = self._load_rows\n\n"
            "    @classmethod\n"
            "    def _get_weight_map(cls, model_path: str) -> dict[str, str]:\n"
            "        import json\n"
            "        import threading\n\n"
            "        if cls._FAST_INDEX_LOCK is None:\n"
            "            cls._FAST_INDEX_LOCK = threading.Lock()\n"
            "        with cls._FAST_INDEX_LOCK:\n"
            "            cached = cls._FAST_INDEX_CACHE.get(model_path)\n"
            "            if cached is not None:\n"
            "                return cached\n"
            '            idx_path = os.path.join(model_path, "model.safetensors.index.json")\n'
            "            wmap: dict[str, str] = {}\n"
            "            if os.path.isfile(idx_path):\n"
            '                with open(idx_path, "r", encoding="utf-8") as f:\n'
            '                    wmap = json.load(f).get("weight_map", {})\n'
            "            cls._FAST_INDEX_CACHE[model_path] = wmap\n"
            "            return wmap\n\n"
            "    @classmethod\n"
            "    def _try_fast_load_rows(\n"
            "        cls,\n"
            "        dst: torch.Tensor,\n"
            "        *,\n"
            "        model_path: str,\n"
            "        layer_id: int,\n"
            "        kind: str,\n"
            "        row_start: int,\n"
            "        rows: int,\n"
            "        full_shape: tuple[int, ...],\n"
            "        elem_size: int,\n"
            "        chunk_bytes: Optional[int] = None,\n"
            "        threads: Optional[int] = None,\n"
            "    ) -> bool:\n"
            "        import json\n"
            "        import struct\n"
            "        import threading\n"
            "        from concurrent.futures import ThreadPoolExecutor\n\n"
            '        if os.environ.get("XTS_ENGRAM_FAST_LOAD", "1") == "0":\n'
            "            return False\n"
            '        if not model_path or dst.device.type != "cpu" or not dst.is_contiguous() or len(full_shape) != 2:\n'
            "            return False\n"
            "        if tuple(dst.shape) != (rows, int(full_shape[1])) or dst.element_size() != elem_size:\n"
            "            return False\n"
            "        if rows <= 0:\n"
            "            return True\n"
            "        wmap = cls._get_weight_map(model_path)\n"
            "        shard_rel = None\n"
            "        tensor_key = None\n"
            '        for k in (f"layers.{layer_id}.engram.embed.{kind}", f"model.layers.{layer_id}.engram.embed.{kind}"):\n'
            "            if k in wmap:\n"
            "                shard_rel = wmap[k]\n"
            "                tensor_key = k\n"
            "                break\n"
            "        if shard_rel is None:\n"
            "            return False\n"
            "        shard_path = os.path.join(model_path, shard_rel)\n"
            "        if not os.path.isfile(shard_path):\n"
            "            return False\n"
            '        with open(shard_path, "rb") as f:\n'
            "            hlen_raw = f.read(8)\n"
            "            if len(hlen_raw) != 8:\n"
            "                return False\n"
            '            hlen = struct.unpack("<Q", hlen_raw)[0]\n'
            "            hdr = json.loads(f.read(hlen))\n"
            "        info = hdr.get(tensor_key)\n"
            "        if not isinstance(info, dict):\n"
            "            return False\n"
            '        if tuple(info.get("shape", ())) != (int(full_shape[0]), int(full_shape[1])):\n'
            "            return False\n"
            '        d_off0, d_off1 = info["data_offsets"]\n'
            "        row_bytes = int(full_shape[1]) * int(elem_size)\n"
            "        if (d_off1 - d_off0) != int(full_shape[0]) * row_bytes:\n"
            "            return False\n"
            "        file_start = 8 + hlen + int(d_off0) + int(row_start) * row_bytes\n"
            "        total_bytes = int(rows) * row_bytes\n"
            "        if dst.numel() * dst.element_size() != total_bytes:\n"
            "            return False\n"
            "        try:\n"
            "            fd = os.open(shard_path, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)\n"
            "        except OSError:\n"
            "            return False\n\n"
            "        t0 = time.perf_counter()\n"
            '        chk = int(chunk_bytes) if chunk_bytes is not None else (max(1, int(os.environ.get("XTS_ENGRAM_FAST_LOAD_CHUNK_MB", "32"))) << 20)\n'
            "        if threads is not None:\n"
            "            n_workers = max(1, int(threads))\n"
            "        elif total_bytes < (64 << 20):\n"
            "            n_workers = 1\n"
            "        else:\n"
            '            n_workers = max(1, int(os.environ.get("XTS_ENGRAM_FAST_LOAD_THREADS", "4")))\n'
            "        ALIGN = 4096\n"
            "        buf_cap = ((chk + 2 * ALIGN + ALIGN - 1) // ALIGN) * ALIGN\n"
            "        dst_ptr = dst.data_ptr()\n"
            "        tl = threading.local()\n"
            "        bufs: list[mmap.mmap] = []\n"
            "        buf_lock = threading.Lock()\n\n"
            "        def _worker(rel: int, size: int) -> None:\n"
            '            buf = getattr(tl, "buf", None)\n'
            "            if buf is None:\n"
            "                buf = mmap.mmap(-1, buf_cap)\n"
            "                with buf_lock:\n"
            "                    bufs.append(buf)\n"
            "                tl.buf = buf\n"
            "                tl.addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))\n"
            "            off = file_start + rel\n"
            "            a0 = (off // ALIGN) * ALIGN\n"
            "            a1 = ((off + size + ALIGN - 1) // ALIGN) * ALIGN\n"
            "            need = (off + size) - a0\n"
            "            view = memoryview(buf)\n"
            "            got = 0\n"
            "            try:\n"
            "                while got < need:\n"
            "                    r = os.preadv(fd, [view[got : a1 - a0]], a0 + got)\n"
            "                    if r <= 0:\n"
            '                        raise OSError(f"short O_DIRECT read on {shard_path}: got={got} need={need}")\n'
            "                    got += r\n"
            "            finally:\n"
            "                view.release()\n"
            "            ctypes.memmove(dst_ptr + rel, tl.addr + (off - a0), size)\n\n"
            '        pool = ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="xts-engram")\n'
            "        try:\n"
            "            futs = []\n"
            "            rel = 0\n"
            "            while rel < total_bytes:\n"
            "                sz = min(chk, total_bytes - rel)\n"
            "                futs.append(pool.submit(_worker, rel, sz))\n"
            "                rel += sz\n"
            "            for fut in futs:\n"
            "                fut.result()\n"
            "        finally:\n"
            "            pool.shutdown(wait=True)\n"
            "            for b in bufs:\n"
            "                b.close()\n"
            "            os.close(fd)\n\n"
            "        dt = max(1e-6, time.perf_counter() - t0)\n"
            "        if total_bytes >= (64 << 20):\n"
            "            logger.info(\n"
            '                "[xts-engram-fast-load] layer=%d kind=%s rows=%d bytes=%.2f GiB threads=%d elapsed=%.2fs (%.2f GB/s)",\n'
            "                layer_id,\n"
            "                kind,\n"
            "                rows,\n"
            "                total_bytes / (1024**3),\n"
            "                n_workers,\n"
            "                dt,\n"
            "                total_bytes / 1e9 / dt,\n"
            "            )\n"
            "        return True\n"
        ),
    ),
    # Patch 25: Hook EngramEmbedding._load_rows into O_DIRECT fast load with safe copy fallback.
    PatchEntry(
        name="engram_embedding_load_rows_fast",
        rel_path="srt/layers/engram.py",
        marker="XTS_A100_ENGRAM_LOAD_ROWS_FAST",
        old=(
            "    def _load_rows(self, param: nn.Parameter, loaded_weight: torch.Tensor):\n"
            "        rows = slice(self.row_start, self.row_start + self.rows)\n"
            "        if self._shared:\n"
            "            param.data[rows].copy_(loaded_weight[rows])\n"
            "        else:\n"
            "            param.data.copy_(loaded_weight[rows])\n"
            "        if self.host_table is not None:\n"
            "            self.host_table.dirty = True\n"
        ),
        new=(
            "    def _load_rows(self, param: nn.Parameter, loaded_weight: torch.Tensor):  # XTS_A100_ENGRAM_LOAD_ROWS_FAST\n"
            "        rows = slice(self.row_start, self.row_start + self.rows)\n"
            "        dst = param.data[rows] if self._shared else param.data\n"
            "        used_fast = False\n"
            '        if os.environ.get("XTS_ENGRAM_FAST_LOAD", "1") != "0":\n'
            "            try:\n"
            "                model_path = get_model().model_path\n"
            '                kind = getattr(param, "_xts_engram_kind", "weight" if param is self.weight else "scale")\n'
            "                used_fast = self._try_fast_load_rows(\n"
            "                    dst,\n"
            "                    model_path=model_path,\n"
            "                    layer_id=self.layer_id,\n"
            "                    kind=kind,\n"
            "                    row_start=self.row_start,\n"
            "                    rows=self.rows,\n"
            "                    full_shape=tuple(int(d) for d in loaded_weight.shape),\n"
            "                    elem_size=int(loaded_weight.element_size()),\n"
            "                )\n"
            "            except Exception as exc:\n"
            "                logger.warning(\n"
            '                    "[xts-engram-fast-load] layer=%d fallback to copy_: %s",\n'
            '                    getattr(self, "layer_id", -1),\n'
            "                    exc,\n"
            "                )\n"
            "        if not used_fast:\n"
            "            dst.copy_(loaded_weight[rows])\n"
            "        if self.host_table is not None:\n"
            "            self.host_table.dirty = True\n"
        ),
    ),
    # Patch 26: Do not stage/unstage _xts_cpu_experts FusedMoE modules through GPU in
    # device_loading_context so XTS_HOT_MTP_GPU repacked Marlin weights stay on CUDA.
    PatchEntry(
        name="loader_skip_stage_xts_cpu_experts",
        rel_path="srt/model_loader/loader.py",
        marker="XTS_A100_SKIP_STAGE_CPU_EXPERTS",
        old=(
            "def device_loading_context(module: torch.nn.Module, target_device: torch.device):\n"
            '    if target_device.type == "cpu":\n'
            "        yield module\n"
            "        return\n"
        ),
        new=(
            "def device_loading_context(module: torch.nn.Module, target_device: torch.device):\n"
            '    if target_device.type == "cpu" or getattr(module, "_xts_cpu_experts", False):  # XTS_A100_SKIP_STAGE_CPU_EXPERTS\n'
            "        yield module\n"
            "        return\n"
        ),
    ),
    # Patch 27: Capture all ragged_verify_mode token tiers (including adaptive small-K
    # buckets such as 4, 8, 16, 20, 28, 32) instead of only bs * captured_req_width.
    PatchEntry(
        name="cuda_graph_runner_capture_ragged_tiers",
        rel_path="srt/model_executor/runner/decode_cuda_graph_runner.py",
        marker="XTS_DSPARK_CAPTURE_RAGGED_TIERS",
        old=(
            "        # Reverse so cuda graphs share memory better.\n"
            "        capture_range = (\n"
            "            tqdm.tqdm(list(reversed(self.capture_bs)))\n"
            "            if get_parallel().tp_rank == 0\n"
            "            else reversed(self.capture_bs)\n"
            "        )\n"
            "        lora_variants = (\n"
            '            [("lora", True), ("nolora", False)]\n'
            "            if self.record_nolora_graph\n"
            "            else [(None, None)]\n"
            "        )\n"
            "        variants = self.attention_graph_variants\n"
            "        attention_variants = (\n"
            "            variants.capture_labels if variants is not None else (None,)\n"
            "        )\n"
            "        for bs in capture_range:\n"
            "            if get_parallel().tp_rank == 0:\n"
            "                avail_mem = get_available_gpu_memory(\n"
            "                    self.model_runner.device,\n"
            "                    self.model_runner.gpu_id,\n"
            "                    empty_cache=False,\n"
            "                )\n"
            "                capture_range.set_description(\n"
            '                    f"Capturing batches ({bs=} {avail_mem=:.2f} GB)"\n'
            "                )\n\n"
            "            for variant_label, _variant_has_lora in lora_variants:\n"
            "                _set_capture_lora_variant(variant_label)\n"
            "                for attention_variant in attention_variants:\n"
            "                    _set_capture_attention_variant(attention_variant)\n"
            "                    with torch_compile_decoration.patch_model(\n"
            "                        self.model_runner.model,\n"
            "                        bs in self.compile_bs,\n"
            "                        num_tokens=bs * self.captured_req_width,\n"
            "                        tp_group=self.model_runner.tp_group,\n"
            "                    ) as forward:\n"
            "                        self.capture_one_shape(\n"
            "                            bs,\n"
            "                            forward,\n"
            "                            stream_idx,\n"
            "                            variant_label,\n"
            "                            attention_variant,\n"
            "                        )\n"
            "        _set_capture_attention_variant(None)\n\n"
            "    def capture_one_shape(\n"
            "        self,\n"
            "        size: int,\n"
            "        forward: Callable,\n"
            "        stream_idx: Optional[int] = None,\n"
            "        variant_label: Optional[str] = None,\n"
            "        attention_variant: Optional[str] = None,\n"
            "    ):\n"
            "        num_tokens = size * self.captured_req_width\n"
            "        bs = self._ragged_capture_slots(num_tokens) if self.ragged_verify_mode else size\n"
        ),
        new=(
            "        # Reverse so cuda graphs share memory better.  # XTS_DSPARK_CAPTURE_RAGGED_TIERS\n"
            "        is_ragged_capture = bool(self.ragged_verify_mode and self.capture_num_tokens)\n"
            "        capture_items = list(\n"
            "            reversed(self.capture_num_tokens if is_ragged_capture else self.capture_bs)\n"
            "        )\n"
            "        capture_range = (\n"
            "            tqdm.tqdm(capture_items)\n"
            "            if get_parallel().tp_rank == 0\n"
            "            else capture_items\n"
            "        )\n"
            "        lora_variants = (\n"
            '            [("lora", True), ("nolora", False)]\n'
            "            if self.record_nolora_graph\n"
            "            else [(None, None)]\n"
            "        )\n"
            "        variants = self.attention_graph_variants\n"
            "        attention_variants = (\n"
            "            variants.capture_labels if variants is not None else (None,)\n"
            "        )\n"
            "        for item in capture_range:\n"
            "            if get_parallel().tp_rank == 0:\n"
            "                avail_mem = get_available_gpu_memory(\n"
            "                    self.model_runner.device,\n"
            "                    self.model_runner.gpu_id,\n"
            "                    empty_cache=False,\n"
            "                )\n"
            '                cap_label = "tokens" if is_ragged_capture else "batches"\n'
            "                capture_range.set_description(\n"
            '                    f"Capturing {cap_label} ({item=} {avail_mem=:.2f} GB)"\n'
            "                )\n\n"
            "            item_num_tokens = item if is_ragged_capture else item * self.captured_req_width\n"
            "            use_compile = (\n"
            "                (\n"
            "                    item % self.captured_req_width == 0\n"
            "                    and (item // self.captured_req_width) in self.compile_bs\n"
            "                )\n"
            "                if is_ragged_capture\n"
            "                else (item in self.compile_bs)\n"
            "            )\n"
            "            for variant_label, _variant_has_lora in lora_variants:\n"
            "                _set_capture_lora_variant(variant_label)\n"
            "                for attention_variant in attention_variants:\n"
            "                    _set_capture_attention_variant(attention_variant)\n"
            "                    with torch_compile_decoration.patch_model(\n"
            "                        self.model_runner.model,\n"
            "                        use_compile,\n"
            "                        num_tokens=item_num_tokens,\n"
            "                        tp_group=self.model_runner.tp_group,\n"
            "                    ) as forward:\n"
            "                        self.capture_one_shape(\n"
            "                            item,\n"
            "                            forward,\n"
            "                            stream_idx,\n"
            "                            variant_label,\n"
            "                            attention_variant,\n"
            "                        )\n"
            "        _set_capture_attention_variant(None)\n\n"
            "    def capture_one_shape(\n"
            "        self,\n"
            "        size: int,\n"
            "        forward: Callable,\n"
            "        stream_idx: Optional[int] = None,\n"
            "        variant_label: Optional[str] = None,\n"
            "        attention_variant: Optional[str] = None,\n"
            "    ):\n"
            "        if self.ragged_verify_mode and self.capture_num_tokens:\n"
            "            num_tokens = size\n"
            "            bs = self._ragged_capture_slots(num_tokens)\n"
            "        else:\n"
            "            num_tokens = size * self.captured_req_width\n"
            "            bs = size\n"
        ),
    ),
    # Patch 28: Make DeepseekV41Indexer.scores in-place on BF16 tensor [t, H, n] to eliminate
    # triple-allocation (3 GiB -> 1 GiB) during 8192-token chunked prefill on 40GB A100.
    PatchEntry(
        name="dsv41_sparse_scores_inplace",
        rel_path="srt/layers/attention/dsv4/dsv41_sparse.py",
        marker="XTS_A100_SCORES_INPLACE",
        old=(
            "    def scores(\n"
            "        self, q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor\n"
            "    ) -> torch.Tensor:\n"
            '        """q [t, H, d], k [n, d], weights [t, H] -> [t, n], summed over all heads."""\n'
            '        s = torch.einsum("bhd,nd->bhn", q, k)\n'
            "        s = (s.relu() * weights.unsqueeze(-1)).sum(dim=1)\n"
            "        return s.float()\n"
        ),
        new=(
            "    def scores(\n"
            "        self, q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor\n"
            "    ) -> torch.Tensor:\n"
            '        """q [t, H, d], k [n, d], weights [t, H] -> [t, n], summed over all heads."""\n'
            '        s = torch.einsum("bhd,nd->bhn", q, k)  # XTS_A100_SCORES_INPLACE\n'
            "        s.relu_()\n"
            "        if s.dtype == weights.dtype:\n"
            "            s.mul_(weights.unsqueeze(-1))\n"
            "        else:\n"
            "            s = s * weights.unsqueeze(-1)\n"
            "        return s.sum(dim=1).float()\n"
        ),
    ),
    # Patch 29: Provide non-None (bs, gamma) zero confidence tensor when bypass_draft=True
    # so dspark_worker_v2 skips compute_confidence_tensor() (which asserts confidence_tap != None on DS41F).
    PatchEntry(
        name="dspark_worker_v2_bypass_confidence",
        rel_path="srt/speculative/dspark_components/dspark_worker_v2.py",
        marker="XTS_DSPARK_ADAPTIVE_BYPASS_CONFIDENCE",
        old=(
            "            proposal = DraftProposal(\n"
            "                draft_block_ids=draft_block_ids_b,\n"
            "                draft_block=draft_block_b,\n"
            "                draft_hidden=None,\n"
            "                confidence=None,\n"
            "                confidence_tap=None,\n"
            "                folded=False,\n"
            "            )\n"
        ),
        new=(
            "            proposal = DraftProposal(\n"
            "                draft_block_ids=draft_block_ids_b,\n"
            "                draft_block=draft_block_b,\n"
            "                draft_hidden=None,\n"
            "                confidence=torch.zeros(  # XTS_DSPARK_ADAPTIVE_BYPASS_CONFIDENCE\n"
            "                    (bs, self.gamma), dtype=torch.float32, device=device\n"
            "                ),\n"
            "                confidence_tap=None,\n"
            "                folded=False,\n"
            "            )\n"
        ),
    ),
    # Patch 30: Software IEEE FP8 E4M3FN decode for Qwen4-Exp pinned PLE gather kernel on SM80
    # (Triton on A100 lacks tl.float8e4nv pointer loads).
    PatchEntry(
        name="qwen4_exp_sm80_fp8_ple_decode",
        rel_path="srt/models/qwen4_exp.py",
        marker="SM80_SW_FP8_PLE_DECODE",
        old=(
            "    offsets = tl.arange(0, BLOCK_D)\n"
            "    mask = offsets < embedding_dim\n"
            "    if is_fp8:\n"
            "        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))\n"
            "    else:\n"
            "        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))\n"
            "    values = tl.load(\n"
            "        weight_ptr + local_idx * embedding_dim + offsets,\n"
            "        mask=mask,\n"
            "        other=0.0,\n"
            "    ).to(tl.bfloat16)\n"
        ),
        new=(
            "    offsets = tl.arange(0, BLOCK_D)\n"
            "    mask = offsets < embedding_dim\n"
            "    if is_fp8:\n"
            "        # SM80_SW_FP8_PLE_DECODE: Triton lacks tl.float8e4nv on SM80; decode IEEE FP8 E4M3FN in registers.\n"
            "        u8_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))\n"
            "        u = tl.load(\n"
            "            u8_ptr + local_idx * embedding_dim + offsets,\n"
            "            mask=mask,\n"
            "            other=0,\n"
            "        ).to(tl.uint32)\n"
            "        sign = (u >> 7) & 1\n"
            "        exp = (u >> 3) & 0xF\n"
            "        mant = u & 7\n"
            "        norm_bits = (sign << 31) | ((exp + 120) << 23) | (mant << 20)\n"
            "        norm_val = norm_bits.to(tl.float32, bitcast=True)\n"
            "        sub_val = tl.where(sign != 0, -1.0, 1.0) * mant.to(tl.float32) * (1.0 / 512.0)\n"
            "        is_nan = (exp == 15) & (mant == 7)\n"
            "        nan_val = tl.full([BLOCK_D], 0x7FC00000, dtype=tl.uint32).to(\n"
            "            tl.float32, bitcast=True\n"
            "        )\n"
            "        values = tl.where(\n"
            "            is_nan, nan_val, tl.where(exp == 0, sub_val, norm_val)\n"
            "        ).to(tl.bfloat16)\n"
            "    else:\n"
            "        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))\n"
            "        values = tl.load(\n"
            "            weight_ptr + local_idx * embedding_dim + offsets,\n"
            "            mask=mask,\n"
            "            other=0.0,\n"
            "        ).to(tl.bfloat16)\n"
        ),
    ),
    # Patch 31: Declare warned_ple_downcast outside load_qwen4_exp_ple_shard so it does not
    # mutate a function attribute on a nested closure that captures params_dict.
    PatchEntry(
        name="qwen4_exp_ple_shard_nonlocal_decl",
        rel_path="srt/models/qwen4_exp.py",
        marker="warned_ple_downcast = False",
        old=(
            "        def load_qwen4_exp_ple_shard(name: str, loaded_weight: torch.Tensor) -> bool:\n"
            '            if ".ngram_embedding.shard_" not in name:\n'
        ),
        new=(
            "        warned_ple_downcast = False\n\n"
            "        def load_qwen4_exp_ple_shard(name: str, loaded_weight: torch.Tensor) -> bool:\n"
            "            nonlocal warned_ple_downcast\n"
            '            if ".ngram_embedding.shard_" not in name:\n'
        ),
    ),
    # Patch 32: Replace load_qwen4_exp_ple_shard._warned_downcast self-reference cycle
    # (which leaked ~432 MiB/layer of pre-Marlin weights on 40 GB GPU0) with nonlocal flag.
    PatchEntry(
        name="qwen4_exp_ple_shard_warn_flag",
        rel_path="srt/models/qwen4_exp.py",
        marker="if not warned_ple_downcast:",
        old=(
            '                if not getattr(load_qwen4_exp_ple_shard, "_warned_downcast", False):\n'
            "                    load_qwen4_exp_ple_shard._warned_downcast = True\n"
        ),
        new=(
            "                if not warned_ple_downcast:\n"
            "                    warned_ple_downcast = True\n"
        ),
    ),
    # Patch 33: Clear params_dict before returning from Qwen4ExpForConditionalGeneration.load_weights
    # so old tensor references are dropped immediately prior to Marlin weight repacking.
    PatchEntry(
        name="qwen4_exp_load_weights_clear_params",
        rel_path="srt/models/qwen4_exp.py",
        marker="params_dict.clear()",
        old=(
            "        for module in self.modules():\n"
            "            if isinstance(module, Qwen3_5GatedDeltaNet):\n"
            "                module.finalize_fused_in_proj()\n\n"
            "        return loaded_params\n"
        ),
        new=(
            "        for module in self.modules():\n"
            "            if isinstance(module, Qwen3_5GatedDeltaNet):\n"
            "                module.finalize_fused_in_proj()\n\n"
            "        params_dict.clear()\n"
            "        return loaded_params\n"
        ),
    ),
    # Patch 34: Persist use_marlin_fallback on ModelOptNvFp4FusedMoEMethod so create_weights
    # can avoid allocating unused NVFP4 swizzled blockscales on SM80 Marlin (~1.875 GiB saved).
    PatchEntry(
        name="modelopt_nvfp4_marlin_init_flag",
        rel_path="srt/layers/quantization/modelopt_quant.py",
        marker="self.use_marlin_fallback = use_marlin_fallback",
        old=(
            '                " quantization with the selected MoE backend. Please use "\n'
            '                "Blackwell and above, or use moe_runner_backend=marlin on SM80+."\n'
            "            )\n"
            "        self.enable_flashinfer_trtllm_moe = (\n"
        ),
        new=(
            '                " quantization with the selected MoE backend. Please use "\n'
            '                "Blackwell and above, or use moe_runner_backend=marlin on SM80+."\n'
            "            )\n"
            "        self.use_marlin_fallback = use_marlin_fallback\n"
            "        self.enable_flashinfer_trtllm_moe = (\n"
        ),
    ),
    # Patch 35: Skip unused w13_blockscale_swizzled allocation when running NVFP4 Marlin MoE.
    PatchEntry(
        name="modelopt_nvfp4_marlin_skip_w13_swizzle",
        rel_path="srt/layers/quantization/modelopt_quant.py",
        marker=(
            "or self.use_marlin_fallback\n"
            "            or get_moe_runner_backend().is_marlin()\n"
            "        ):\n"
            "            layer.w13_blockscale_swizzled = None"
        ),
        old=(
            "        if (\n"
            "            self.enable_flashinfer_trtllm_moe\n"
            "            or get_moe_runner_backend().is_flashinfer_megamoe()\n"
            "        ):\n"
            "            layer.w13_blockscale_swizzled = None\n"
        ),
        new=(
            "        if (\n"
            "            self.enable_flashinfer_trtllm_moe\n"
            "            or get_moe_runner_backend().is_flashinfer_megamoe()\n"
            "            or self.use_marlin_fallback\n"
            "            or get_moe_runner_backend().is_marlin()\n"
            "        ):\n"
            "            layer.w13_blockscale_swizzled = None\n"
        ),
    ),
    # Patch 36: Skip unused w2_blockscale_swizzled allocation when running NVFP4 Marlin MoE.
    PatchEntry(
        name="modelopt_nvfp4_marlin_skip_w2_swizzle",
        rel_path="srt/layers/quantization/modelopt_quant.py",
        marker=(
            "or self.use_marlin_fallback\n"
            "            or get_moe_runner_backend().is_marlin()\n"
            "        ):\n"
            "            layer.w2_blockscale_swizzled = None"
        ),
        old=(
            "        if (\n"
            "            self.enable_flashinfer_trtllm_moe\n"
            "            or get_moe_runner_backend().is_flashinfer_megamoe()\n"
            "        ):\n"
            "            layer.w2_blockscale_swizzled = None\n"
        ),
        new=(
            "        if (\n"
            "            self.enable_flashinfer_trtllm_moe\n"
            "            or get_moe_runner_backend().is_flashinfer_megamoe()\n"
            "            or self.use_marlin_fallback\n"
            "            or get_moe_runner_backend().is_marlin()\n"
            "        ):\n"
            "            layer.w2_blockscale_swizzled = None\n"
        ),
    ),
    # Patch 37: Use sgl_kernel.flash_attn.flash_attn_varlen_func on SM80 when standalone
    # flash_attn / flash-attn-4 packages are absent in QSA packed varlen decode.
    PatchEntry(
        name="qsa_decode_sgl_kernel_fa3_fallback",
        rel_path="srt/layers/attention/qwen_sparse_attn_backend.py",
        marker="from sgl_kernel.flash_attn import",
        old=(
            "        return flash_attn_varlen_func\n"
            "    except ImportError as exc:\n"
            "        raise ImportError(\n"
            '            "QSA decode requires flash_attn (FA2) or flash-attn-4 "\n'
            '            "(FA4 cute) for its packed varlen fallback."\n'
            "        ) from exc\n"
        ),
        new=(
            "        return flash_attn_varlen_func\n"
            "    except ImportError:\n"
            "        pass\n"
            "    try:\n"
            "        from sgl_kernel.flash_attn import (\n"
            "            flash_attn_varlen_func as sgl_flash_attn_varlen_func,\n"
            "            is_fa3_supported,\n"
            "        )\n\n"
            "        if is_fa3_supported():\n"
            "            return sgl_flash_attn_varlen_func\n"
            "    except ImportError:\n"
            "        pass\n"
            "    raise ImportError(\n"
            '        "QSA decode requires flash_attn (FA2), flash-attn-4 "\n'
            '        "(FA4 cute), or sgl_kernel.flash_attn for its packed varlen fallback."\n'
            "    )\n"
        ),
    ),
    # Patch 38: Import argparse in Device arg group for BooleanOptionalAction.
    PatchEntry(
        name="device_sleep_on_idle_imports",
        rel_path="srt/arg_groups/fields/device.py",
        marker="from sglang.srt.arg_groups.arg_utils import A, Arg, Derived",
        old=(
            "from __future__ import annotations\n\n"
            "from typing import (\n"
            "    Callable,\n"
            "    List,\n"
            "    Optional,\n"
            ")\n\n"
            "import msgspec\n\n"
            "from sglang.srt.arg_groups.arg_utils import A, Derived\n"
        ),
        new=(
            "from __future__ import annotations\n\n"
            "import argparse\n"
            "from typing import (\n"
            "    Callable,\n"
            "    List,\n"
            "    Optional,\n"
            ")\n\n"
            "import msgspec\n\n"
            "from sglang.srt.arg_groups.arg_utils import A, Arg, Derived\n"
        ),
    ),
    # Patch 39: Default sleep_on_idle=True project-wide with --no-sleep-on-idle opt-out.
    PatchEntry(
        name="device_sleep_on_idle_default_true",
        rel_path="srt/arg_groups/fields/device.py",
        marker="action=argparse.BooleanOptionalAction",
        old=(
            '    sleep_on_idle: A[bool, "Reduce CPU usage when sglang is idle."] = False\n'
        ),
        new=(
            "    sleep_on_idle: A[\n"
            "        bool,\n"
            "        Arg(\n"
            '            help="Reduce CPU usage when sglang is idle (enabled by default in xiaotu-sglang; pass --no-sleep-on-idle to disable).",\n'
            "            action=argparse.BooleanOptionalAction,\n"
            "        ),\n"
            "    ] = True\n"
        ),
    ),
    # SM80 Qwen4 fast decode optimizations (all gated on XTS_QWEN4_SM80_OPT=1).
    PatchEntry(
        name="fused_moe_sm80_mtp_marlin",
        rel_path="srt/layers/moe/fused_moe_triton/layer.py",
        marker="XTS_SM80_MTP_MARLIN_FORWARD",
        old=(
            "            from sglang.srt.layers.moe.cuda_hybrid_moe import forward_hybrid_moe\n"
            "            return forward_hybrid_moe(self, hidden_states, topk_output)\n"
            "        if self._use_ascend_fuseep:\n"
        ),
        new=(
            "            from sglang.srt.layers.moe.cuda_hybrid_moe import forward_hybrid_moe\n"
            "            return forward_hybrid_moe(self, hidden_states, topk_output)\n"
            "        # XTS_SM80_MTP_MARLIN_FORWARD\n"
            "        if getattr(self, \"_xts_sm80_mtp_marlin\", False):\n"
            "            from sglang.srt.layers.sm80_qwen4_opt import forward_sm80_mtp_marlin_moe\n"
            "            return forward_sm80_mtp_marlin_moe(self, hidden_states, topk_output)\n"
            "        if self._use_ascend_fuseep:\n"
        ),
    ),
    PatchEntry(
        name="qwen4_exp_sm80_target_quant_hook",
        rel_path="srt/models/qwen4_exp.py",
        marker="XTS_QWEN4_SM80_TARGET_OPT",
        old=(
            "        for module in self.modules():\n"
            "            if isinstance(module, Qwen3_5GatedDeltaNet):\n"
            "                module.finalize_fused_in_proj()\n\n"
            "        params_dict.clear()\n"
            "        return loaded_params\n"
        ),
        new=(
            "        # XTS_QWEN4_SM80_TARGET_OPT\n"
            "        import os as _xts_os\n"
            "        if _xts_os.environ.get(\"XTS_QWEN4_SM80_OPT\", \"0\") == \"1\":\n"
            "            from sglang.srt.layers.sm80_qwen4_opt import quantize_qwen4_target_sm80\n"
            "            quantize_qwen4_target_sm80(self)\n\n"
            "        for module in self.modules():\n"
            "            if isinstance(module, Qwen3_5GatedDeltaNet):\n"
            "                module.finalize_fused_in_proj()\n\n"
            "        params_dict.clear()\n"
            "        return loaded_params\n"
        ),
    ),
    PatchEntry(
        name="qwen4_exp_mtp_sm80_quant_and_private_head",
        rel_path="srt/models/qwen4_exp_mtp.py",
        marker="XTS_QWEN4_SM80_MTP_OPT",
        old=(
            "        self._set_hc_logits_hidden_states(\n"
            "            logits_output, hc_hidden_states, forward_batch\n"
            "        )\n"
            "        return logits_output\n\n\n"
            "EntryClass = [Qwen4ExpForCausalLMMTP]\n"
        ),
        new=(
            "        self._set_hc_logits_hidden_states(\n"
            "            logits_output, hc_hidden_states, forward_batch\n"
            "        )\n"
            "        return logits_output\n\n"
            "    # XTS_QWEN4_SM80_MTP_OPT\n"
            "    def set_embed_and_head(self, embed, head):\n"
            "        if getattr(self, \"_xts_private_draft_head\", False):\n"
            "            return super().set_embed_and_head(embed, None)\n"
            "        return super().set_embed_and_head(embed, head)\n\n"
            "    def set_lm_head_from_target(self, target_lm_head):\n"
            "        if getattr(self, \"_xts_private_draft_head\", False):\n"
            "            return\n"
            "        return super().set_lm_head_from_target(target_lm_head)\n\n"
            "    def load_weights(self, weights, is_mtp: bool = False):\n"
            "        import os as _xts_os\n"
            "        if _xts_os.environ.get(\"XTS_QWEN4_SM80_OPT\", \"0\") != \"1\":\n"
            "            return super().load_weights(weights, is_mtp=is_mtp)\n"
            "        raw_lm_head_weight = None\n"
            "        def _tee_weights():\n"
            "            nonlocal raw_lm_head_weight\n"
            "            for name, loaded_weight in weights:\n"
            "                if name in (\"lm_head.weight\", \"model.language_model.lm_head.weight\"):\n"
            "                    raw_lm_head_weight = loaded_weight\n"
            "                yield name, loaded_weight\n"
            "        loaded = super().load_weights(_tee_weights(), is_mtp=is_mtp)\n"
            "        from sglang.srt.layers.sm80_qwen4_opt import quantize_qwen4_mtp_sm80\n"
            "        quantize_qwen4_mtp_sm80(self, raw_lm_head_weight=raw_lm_head_weight)\n"
            "        return loaded\n\n\n"
            "EntryClass = [Qwen4ExpForCausalLMMTP]\n"
        ),
    ),
    PatchEntry(
        name="qsa_sm80_direct_paged_decode",
        rel_path="srt/layers/attention/qwen_sparse_attn_backend.py",
        marker="XTS_SM80_QSA_PAGED_DECODE",
        old=(
            "        trtllm_decode = _resolve_trtllm_sparse_decode()\n"
            "        if trtllm_decode is not None:\n"
            "            return self._forward_trtllm_sparse(\n"
            "                q,\n"
            "                k_buffer,\n"
            "                v_buffer,\n"
            "                layer,\n"
            "                forward_batch,\n"
            "                metadata,\n"
            "                topk_indices,\n"
            "                trtllm_decode,\n"
            "            )\n\n"
            "        batch, topk = topk_indices.shape\n"
        ),
        new=(
            "        trtllm_decode = _resolve_trtllm_sparse_decode()\n"
            "        if trtllm_decode is not None:\n"
            "            return self._forward_trtllm_sparse(\n"
            "                q,\n"
            "                k_buffer,\n"
            "                v_buffer,\n"
            "                layer,\n"
            "                forward_batch,\n"
            "                metadata,\n"
            "                topk_indices,\n"
            "                trtllm_decode,\n"
            "            )\n"
            "        # XTS_SM80_QSA_PAGED_DECODE\n"
            "        import os as _xts_os\n"
            "        if (\n"
            "            _xts_os.environ.get(\"XTS_QWEN4_SM80_OPT\", \"0\") == \"1\"\n"
            "            and _xts_os.environ.get(\"XTS_SM80_QSA_PAGED\", \"1\") == \"1\"\n"
            "        ):\n"
            "            from sglang.srt.layers.sm80_qwen4_opt import sm80_qsa_paged_sparse_decode\n"
            "            req_indices = (\n"
            "                metadata.row_req_pool_indices\n"
            "                if metadata.row_req_pool_indices is not None\n"
            "                else forward_batch.req_pool_indices\n"
            "            )\n"
            "            return sm80_qsa_paged_sparse_decode(\n"
            "                q,\n"
            "                k_buffer,\n"
            "                v_buffer,\n"
            "                self.req_to_token_pool.req_to_token,\n"
            "                req_indices,\n"
            "                topk_indices,\n"
            "                metadata.sequence_lengths,\n"
            "                layer.scaling,\n"
            "            )\n\n"
            "        batch, topk = topk_indices.shape\n"
        ),
    ),
    PatchEntry(
        name="decode_cuda_graph_runner_ragged_defaults",
        rel_path="srt/model_executor/runner/decode_cuda_graph_runner.py",
        marker="XTS_DECODE_RUNNER_RAGGED_DEFAULTS",
        old=(
            "class DecodeCudaGraphRunner(BaseCudaGraphRunner):\n"
            '    """Decode-phase CUDA graph runner.\n'
        ),
        new=(
            "class DecodeCudaGraphRunner(BaseCudaGraphRunner):\n"
            "    # XTS_DECODE_RUNNER_RAGGED_DEFAULTS: subclasses (EAGLEDraftCudaGraphRunner) skip super().__init__.\n"
            "    ragged_verify_mode: bool = False\n"
            "    capture_num_tokens = None\n"
            '    """Decode-phase CUDA graph runner.\n'
        ),
    ),
    PatchEntry(
        name="qsa_sm80_fp8_kv_chunk_prefill",
        rel_path="srt/layers/attention/qwen_sparse_attn_backend.py",
        marker="XTS_QSA_FP8_KV_CHUNK_PREFILL",
        old=(
            "        output = sparse_gqa_fwd_interface_triton_ck(\n"
            "            q.contiguous(),\n"
            "            torch.cat(k_parts),\n"
            "            torch.cat(v_parts),\n"
            "            topk_indices,\n"
            "            cu_seqlens_q,\n"
            "            cu_seqlens_k,\n"
            "            sequence_lens_tensor,\n"
            "            layer.scaling,\n"
            "        )\n"
        ),
        new=(
            "        # XTS_QSA_FP8_KV_CHUNK_PREFILL: dequantize FP8 cached K/V to q.dtype before Triton tl.dot on SM80.\n"
            "        _k_cat = torch.cat(k_parts)\n"
            "        _v_cat = torch.cat(v_parts)\n"
            "        if _k_cat.dtype != q.dtype:\n"
            "            _k_cat = _k_cat.to(q.dtype)\n"
            "            _v_cat = _v_cat.to(q.dtype)\n"
            "        output = sparse_gqa_fwd_interface_triton_ck(\n"
            "            q.contiguous(),\n"
            "            _k_cat,\n"
            "            _v_cat,\n"
            "            topk_indices,\n"
            "            cu_seqlens_q,\n"
            "            cu_seqlens_k,\n"
            "            sequence_lens_tensor,\n"
            "            layer.scaling,\n"
            "        )\n"
        ),
    ),
    # Default enable_cache_report=True with --no-enable-cache-report opt-out.
    PatchEntry(
        name="serving_cache_report_imports",
        rel_path="srt/arg_groups/fields/serving.py",
        marker="import argparse\nimport json\n",
        old="from __future__ import annotations\n\nimport json\n",
        new="from __future__ import annotations\n\nimport argparse\nimport json\n",
    ),
    PatchEntry(
        name="serving_cache_report_default_true",
        rel_path="srt/arg_groups/fields/serving.py",
        marker="pass --no-enable-cache-report to disable",
        old=(
            "    enable_cache_report: A[\n"
            "        bool,\n"
            '        "Return number of cached tokens in usage.prompt_tokens_details for each openai request.",\n'
            "    ] = False\n"
        ),
        new=(
            "    enable_cache_report: A[\n"
            "        bool,\n"
            "        Arg(\n"
            '            help="Return number of cached tokens in usage.prompt_tokens_details for each openai request (enabled by default in xiaotu-sglang; pass --no-enable-cache-report to disable).",\n'
            "            action=argparse.BooleanOptionalAction,\n"
            "        ),\n"
            "    ] = True\n"
        ),
    ),
    # Qwen4 output-side rank-2 projection (OpenUncensored edit.safetensors), controlled by
    # XTS_QWEN4_OUTPUT_EDIT_PATH / XTS_QWEN4_OUTPUT_EDIT_SCALE.
    PatchEntry(
        name="qwen4_exp_output_edit_init",
        rel_path="srt/models/qwen4_exp.py",
        marker='self.register_buffer("_xts_attn_edit_b", None, persistent=False)',
        old=(
            "        self.hc_count = config.hc_count\n"
            "        self.hidden_size = config.hidden_size\n"
            "        self.ple = None\n"
        ),
        new=(
            "        self.hc_count = config.hc_count\n"
            "        self.hidden_size = config.hidden_size\n"
            "        self.ple = None\n"
            '        self.register_buffer("_xts_attn_edit_b", None, persistent=False)\n'
            '        self.register_buffer("_xts_attn_edit_neg_sbt", None, persistent=False)\n'
            '        self.register_buffer("_xts_mlp_edit_b", None, persistent=False)\n'
            '        self.register_buffer("_xts_mlp_edit_neg_sbt", None, persistent=False)\n'
        ),
    ),
    PatchEntry(
        name="qwen4_exp_output_edit_attn",
        rel_path="srt/models/qwen4_exp.py",
        marker="self._xts_attn_edit_b, self._xts_attn_edit_neg_sbt",
        old=(
            "        if not forward_batch.forward_mode.is_idle():\n"
            "            hidden_states = attn_tp_all_reduce(hidden_states)\n"
            "        hidden_states = self.attn_hyper_connection.combine(hidden_states, residual)\n"
        ),
        new=(
            "        if not forward_batch.forward_mode.is_idle():\n"
            "            hidden_states = attn_tp_all_reduce(hidden_states)\n"
            "            if self._xts_attn_edit_b is not None:\n"
            "                hidden_states = _apply_qwen4_output_edit(\n"
            "                    hidden_states, self._xts_attn_edit_b, self._xts_attn_edit_neg_sbt\n"
            "                )\n"
            "        hidden_states = self.attn_hyper_connection.combine(hidden_states, residual)\n"
        ),
    ),
    PatchEntry(
        name="qwen4_exp_output_edit_mlp",
        rel_path="srt/models/qwen4_exp.py",
        marker="self._xts_mlp_edit_b, self._xts_mlp_edit_neg_sbt",
        old=(
            "    def _postprocess_qwen4_exp_layer(\n"
            "        self,\n"
            "        hidden_states: torch.Tensor,\n"
            "        residual: Optional[torch.Tensor],\n"
            "        forward_batch: ForwardBatch,\n"
            "    ):\n"
            "        hidden_states = self.mlp_hyper_connection.combine(hidden_states, residual)\n"
        ),
        new=(
            "    def _postprocess_qwen4_exp_layer(\n"
            "        self,\n"
            "        hidden_states: torch.Tensor,\n"
            "        residual: Optional[torch.Tensor],\n"
            "        forward_batch: ForwardBatch,\n"
            "    ):\n"
            "        if self._xts_mlp_edit_b is not None and not forward_batch.forward_mode.is_idle():\n"
            "            hidden_states = _apply_qwen4_output_edit(\n"
            "                hidden_states, self._xts_mlp_edit_b, self._xts_mlp_edit_neg_sbt\n"
            "            )\n"
            "        hidden_states = self.mlp_hyper_connection.combine(hidden_states, residual)\n"
        ),
    ),
    PatchEntry(
        name="qwen4_exp_output_edit_helpers",
        rel_path="srt/models/qwen4_exp.py",
        marker="def _apply_qwen4_output_edit(",
        old=(
            "        return hidden_states, None\n\n\n"
            "class Qwen4ExpLinearDecoderLayer(\n"
        ),
        new=(
            "        return hidden_states, None\n\n\n"
            "def _apply_qwen4_output_edit(\n"
            "    hidden_states: torch.Tensor,\n"
            "    b: Optional[torch.Tensor],\n"
            "    neg_sbt: Optional[torch.Tensor],\n"
            ") -> torch.Tensor:\n"
            "    if b is None or neg_sbt is None or hidden_states.numel() == 0:\n"
            "        return hidden_states\n"
            "    if b.dtype != hidden_states.dtype:\n"
            "        b = b.to(dtype=hidden_states.dtype)\n"
            "        neg_sbt = neg_sbt.to(dtype=hidden_states.dtype)\n"
            "    if hidden_states.ndim == 2:\n"
            "        return torch.addmm(hidden_states, torch.matmul(hidden_states, b), neg_sbt)\n"
            "    return hidden_states + torch.matmul(torch.matmul(hidden_states, b), neg_sbt)\n\n\n"
            "def _load_qwen4_output_edit(model: nn.Module) -> int:\n"
            "    import os as _xts_oe_os\n\n"
            "    def _set_edit_buf(mod: nn.Module, name: str, val: torch.Tensor) -> None:\n"
            "        if hasattr(mod, name) and name not in mod._buffers:\n"
            "            delattr(mod, name)\n"
            "        mod.register_buffer(name, val, persistent=False)\n\n"
            '    edit_path = _xts_oe_os.environ.get("XTS_QWEN4_OUTPUT_EDIT_PATH", "").strip()\n'
            "    if not edit_path:\n"
            "        return 0\n"
            '    scale = float(_xts_oe_os.environ.get("XTS_QWEN4_OUTPUT_EDIT_SCALE", "1.0"))\n'
            "    if scale == 0.0:\n"
            '        logger.info("XTS Qwen4 output edit: disabled (XTS_QWEN4_OUTPUT_EDIT_SCALE=0)")\n'
            "        return 0\n"
            "    if not _xts_oe_os.path.isfile(edit_path):\n"
            "        raise FileNotFoundError(\n"
            '            f"XTS_QWEN4_OUTPUT_EDIT_PATH not found: {edit_path}"\n'
            "        )\n"
            "    from safetensors.torch import load_file as _xts_load_safetensors\n\n"
            '    tensors = _xts_load_safetensors(edit_path, device="cpu")\n'
            '    lm = getattr(model, "model", model)\n'
            '    start_layer = getattr(lm, "start_layer", 0)\n'
            '    end_layer = getattr(lm, "end_layer", len(lm.layers))\n'
            "    n_layers = 0\n"
            "    eff_s_seen = None\n"
            "    for layer_id in range(start_layer, end_layer):\n"
            "        layer = lm.layers[layer_id]\n"
            '        pfx = f"model.language_model.layers.{layer_id}."\n'
            "        attn_b_key = None\n"
            "        for cand in (\n"
            '            f"{pfx}linear_attn.out_proj.weight.B",\n'
            '            f"{pfx}self_attn.o_proj.weight.B",\n'
            "        ):\n"
            "            if cand in tensors:\n"
            "                attn_b_key = cand\n"
            "                break\n"
            '        exp_b_key = f"{pfx}mlp.experts.down_proj.B"\n'
            '        sh_b_key = f"{pfx}mlp.shared_expert.down_proj.weight.B"\n'
            "        has_exp = exp_b_key in tensors\n"
            "        has_sh = sh_b_key in tensors\n"
            "        if attn_b_key is None and not has_exp and not has_sh:\n"
            "            continue\n"
            "        ref_param = layer.attn_hyper_connection.hc_norm.weight\n"
            "        dev = ref_param.device\n"
            "        dtype = (\n"
            "            ref_param.dtype\n"
            "            if ref_param.dtype in (torch.bfloat16, torch.float16)\n"
            "            else torch.bfloat16\n"
            "        )\n"
            "        if attn_b_key is not None:\n"
            '            s_key = attn_b_key[:-2] + ".s"\n'
            "            b_cpu = tensors[attn_b_key].float()\n"
            "            eff_s = float(tensors[s_key].item()) * scale\n"
            "            if b_cpu.ndim != 2 or b_cpu.shape[0] != layer.hidden_size:\n"
            "                raise ValueError(\n"
            '                    f"Unexpected output edit shape {tuple(b_cpu.shape)} for {attn_b_key}"\n'
            "                )\n"
            "            _set_edit_buf(\n"
            '                layer, "_xts_attn_edit_b", b_cpu.to(device=dev, dtype=dtype).contiguous()\n'
            "            )\n"
            "            _set_edit_buf(\n"
            "                layer,\n"
            '                "_xts_attn_edit_neg_sbt",\n'
            "                (-eff_s * b_cpu.T).to(device=dev, dtype=dtype).contiguous(),\n"
            "            )\n"
            "            eff_s_seen = eff_s\n"
            "        if has_exp or has_sh:\n"
            "            if has_exp and has_sh:\n"
            "                b_exp = tensors[exp_b_key].float()\n"
            "                b_sh = tensors[sh_b_key].float()\n"
            '                s_exp = float(tensors[exp_b_key[:-2] + ".s"].item())\n'
            '                s_sh = float(tensors[sh_b_key[:-2] + ".s"].item())\n'
            "                if not torch.allclose(b_exp, b_sh, atol=1e-5) or abs(s_exp - s_sh) > 1e-5:\n"
            "                    raise ValueError(\n"
            '                        f"Layer {layer_id}: mlp.experts and mlp.shared_expert edit bases/strengths differ; "\n'
            '                        "combined MLP output projection requires identical layer basis"\n'
            "                    )\n"
            "                b_cpu, raw_s = b_exp, s_exp\n"
            "            elif has_exp:\n"
            "                b_cpu = tensors[exp_b_key].float()\n"
            '                raw_s = float(tensors[exp_b_key[:-2] + ".s"].item())\n'
            "            else:\n"
            "                b_cpu = tensors[sh_b_key].float()\n"
            '                raw_s = float(tensors[sh_b_key[:-2] + ".s"].item())\n'
            "            eff_s = raw_s * scale\n"
            "            if b_cpu.ndim != 2 or b_cpu.shape[0] != layer.hidden_size:\n"
            "                raise ValueError(\n"
            '                    f"Unexpected output edit shape {tuple(b_cpu.shape)} for layer {layer_id} mlp"\n'
            "                )\n"
            "            _set_edit_buf(\n"
            '                layer, "_xts_mlp_edit_b", b_cpu.to(device=dev, dtype=dtype).contiguous()\n'
            "            )\n"
            "            _set_edit_buf(\n"
            "                layer,\n"
            '                "_xts_mlp_edit_neg_sbt",\n'
            "                (-eff_s * b_cpu.T).to(device=dev, dtype=dtype).contiguous(),\n"
            "            )\n"
            "            eff_s_seen = eff_s\n"
            "        n_layers += 1\n"
            "    logger.info(\n"
            '        "XTS Qwen4 output edit: loaded %s (layers=%d, scale=%.3f, eff_s=%s)",\n'
            "        edit_path,\n"
            "        n_layers,\n"
            "        scale,\n"
            '        f"{eff_s_seen:.3f}" if eff_s_seen is not None else "n/a",\n'
            "    )\n"
            "    return n_layers\n\n\n"
            "class Qwen4ExpLinearDecoderLayer(\n"
        ),
    ),
    PatchEntry(
        name="qwen4_exp_output_edit_load",
        rel_path="srt/models/qwen4_exp.py",
        marker="_load_qwen4_output_edit(self)",
        old=(
            "        for module in self.modules():\n"
            "            if isinstance(module, Qwen3_5GatedDeltaNet):\n"
            "                module.finalize_fused_in_proj()\n\n"
            "        params_dict.clear()\n"
            "        return loaded_params\n"
        ),
        new=(
            "        for module in self.modules():\n"
            "            if isinstance(module, Qwen3_5GatedDeltaNet):\n"
            "                module.finalize_fused_in_proj()\n\n"
            "        _load_qwen4_output_edit(self)\n"
            "        params_dict.clear()\n"
            "        return loaded_params\n"
        ),
    ),
    # ------------------------------------------------------------------
    # Phase 4 (xtier v0.2.2 - v0.2.5): Strictly lossless (TVD=0) DS4.1
    # speedups — incremental idempotent patches matching SGLang 98fce73d
    # and Phase 1-3 patched trees.
    # ------------------------------------------------------------------
    # Patch 31: Attach private SM80 W4A16 NVFP4 (4/6-MSE) draft LM head
    # without modifying target lm_head.weight (strict TVD=0).
    PatchEntry(
        name="dspark_draft_lmhead_attach",
        rel_path="srt/models/deepseek_v4_dspark.py",
        marker="XTS_DSPARK_DRAFT_LMHEAD_FP4_ATTACH",
        old=(
            "        if not self.uses_own_vocab_modules:\n"
            "            self.embed_tokens = embed_tokens\n"
            "            self.lm_head = lm_head\n"
            "        self.markov_head.configure_tp_shard(lm_head=self.lm_head)\n"
        ),
        new=(
            "        if not self.uses_own_vocab_modules:\n"
            "            self.embed_tokens = embed_tokens\n"
            "            self.lm_head = lm_head\n"
            "        self.markov_head.configure_tp_shard(lm_head=self.lm_head)\n"
            "        from sglang.srt.speculative.dspark_components.dspark_draft_lmhead import (  # XTS_DSPARK_DRAFT_LMHEAD_FP4_ATTACH\n"
            "            attach_sm80_nvfp4_draft_lm_head,\n"
            "        )\n"
            "        attach_sm80_nvfp4_draft_lm_head(self.lm_head)\n"
        ),
    ),
    # Patch 32: Route DSpark draft projection through private NVFP4 head if attached.
    PatchEntry(
        name="dspark_draft_lmhead_project",
        rel_path="srt/models/dspark.py",
        marker="XTS_DSPARK_DRAFT_LMHEAD_FP4_PROJECT",
        old=(
            "def project_through_lm_head(hidden: torch.Tensor, lm_head: nn.Module) -> torch.Tensor:\n"
            '    """Project draft hidden states through the target head; a quantized head\n'
            '    stores `weight` packed, so it needs its own kernel instead of a matmul."""\n'
            "    quant_method = lm_head.quant_method\n"
        ),
        new=(
            "def project_through_lm_head(hidden: torch.Tensor, lm_head: nn.Module) -> torch.Tensor:\n"
            '    """Project draft hidden states through the target head; a quantized head\n'
            '    stores `weight` packed, so it needs its own kernel instead of a matmul."""\n'
            "    from sglang.srt.speculative.dspark_components.dspark_draft_lmhead import (  # XTS_DSPARK_DRAFT_LMHEAD_FP4_PROJECT\n"
            "        project_draft_lm_head,\n"
            "    )\n"
            "    _xts_out = project_draft_lm_head(hidden, lm_head)\n"
            "    if _xts_out is not None:\n"
            "        return _xts_out\n"
            "    quant_method = lm_head.quant_method\n"
        ),
    ),
    # Patch 33: Pin DeepseekV4ForCausalLMDSpark draft gamma to native dspark_block_size when decoupled.
    PatchEntry(
        name="dspark_superblock_model_init",
        rel_path="srt/models/deepseek_v4_dspark.py",
        marker="XTS_DSPARK_SUPERBLOCK_MODEL_INIT",
        old=(
            "        self.sample_from_anchor = get_dspark_sample_from_anchor(config)\n"
            "        self.block_size = self.gamma\n"
        ),
        new=(
            "        self.sample_from_anchor = get_dspark_sample_from_anchor(config)\n"
            "        self.block_size = self.gamma\n"
            "        from sglang.srt.speculative.dspark_components.dspark_superblock import (  # XTS_DSPARK_SUPERBLOCK_MODEL_INIT\n"
            "            maybe_resolve_draft_model_gamma,\n"
            "        )\n"
            "        maybe_resolve_draft_model_gamma(self)\n"
        ),
    ),
    # Patch 34: Pin draft ModelRunner decode_num_tokens_per_req to native draft_gamma when decoupled.
    PatchEntry(
        name="dspark_superblock_runner_decode_tokens",
        rel_path="srt/model_executor/model_runner.py",
        marker="XTS_DSPARK_SUPERBLOCK_RUNNER_TOKENS",
        old=(
            "                if not get_dspark_sample_from_anchor(self.model_config.hf_config):\n"
            "                    if num_draft_tokens is None:\n"
            "                        num_draft_tokens = get_spec().speculative_num_draft_tokens\n"
            "                    return int(num_draft_tokens)\n"
        ),
        new=(
            "                _xts_sample_anchor = get_dspark_sample_from_anchor(self.model_config.hf_config)\n"
            "                from sglang.srt.speculative.dspark_components.dspark_superblock import (  # XTS_DSPARK_SUPERBLOCK_RUNNER_TOKENS\n"
            "                    resolve_draft_decode_num_tokens_per_req,\n"
            "                )\n"
            "                _xts_dg_tokens = resolve_draft_decode_num_tokens_per_req(\n"
            "                    self.model_config.hf_config,\n"
            "                    num_draft_tokens,\n"
            "                    _xts_sample_anchor,\n"
            "                )\n"
            "                if _xts_dg_tokens is not None:\n"
            "                    return _xts_dg_tokens\n"
            "                if not _xts_sample_anchor:\n"
            "                    if num_draft_tokens is None:\n"
            "                        num_draft_tokens = get_spec().speculative_num_draft_tokens\n"
            "                    return int(num_draft_tokens)\n"
        ),
    ),
    # Patch 35: Decouple DSparkWorkerV2 proposer to native draft_gamma when verify_stride > block_size.
    PatchEntry(
        name="dspark_superblock_worker_init",
        rel_path="srt/speculative/dspark_components/dspark_worker_v2.py",
        marker="XTS_DSPARK_SUPERBLOCK_WORKER_INIT",
        old=(
            "            tp_sync=self._tp_sync,\n"
            "            dp_moe_sync=self._draft_is_moe and get_parallel().enable_dp_attention,\n"
            "        )\n"
            "        self._verify_epilogue = None\n"
        ),
        new=(
            "            tp_sync=self._tp_sync,\n"
            "            dp_moe_sync=self._draft_is_moe and get_parallel().enable_dp_attention,\n"
            "        )\n"
            "        from sglang.srt.speculative.dspark_components.dspark_superblock import (  # XTS_DSPARK_SUPERBLOCK_WORKER_INIT\n"
            "            maybe_decouple_dspark_worker,\n"
            "        )\n"
            "        maybe_decouple_dspark_worker(self)\n"
            "        self._verify_epilogue = None\n"
        ),
    ),
    # Patch 36: Build DsparkDraftSampler at native draft_gamma with private output buffer when decoupled.
    PatchEntry(
        name="dspark_superblock_draft_sampler",
        rel_path="srt/speculative/dspark_components/dspark_worker_v2.py",
        marker="XTS_DSPARK_SUPERBLOCK_DRAFT_SAMPLER",
        old=(
            "    def _maybe_build_draft_sampler(self, *, available_memory_gb: float):\n"
            "        return maybe_build_draft_sampler(\n"
            "            draft_model=self.draft_model,\n"
            "            gamma=self.gamma,\n"
            "            max_bs=max(get_exec().graph.cuda_graph_config.decode.bs),\n"
            "            device=self.device,\n"
            "            tp_rank=self.model_runner.tp_rank,\n"
            "            tp_sync=self._tp_sync,\n"
            "            available_memory_gb=available_memory_gb,\n"
            "            confidence_fn=(\n"
            "                self._verify_planner.compute_confidence_tensor\n"
            "                if self._verify_planner.carries_confidence\n"
            "                else None\n"
            "            ),\n"
            "            out=(\n"
            "                self._verify_epilogue.draft_tokens_buf\n"
            "                if self._verify_epilogue is not None\n"
            "                else None\n"
            "            ),\n"
            "        )\n"
        ),
        new=(
            "    def _maybe_build_draft_sampler(self, *, available_memory_gb: float):\n"
            "        _xts_dg = getattr(self, \"_xts_draft_gamma\", None)  # XTS_DSPARK_SUPERBLOCK_DRAFT_SAMPLER\n"
            "        _xts_eff_gamma = int(_xts_dg) if _xts_dg is not None else self.gamma\n"
            "        _xts_out = (\n"
            "            None\n"
            "            if _xts_dg is not None\n"
            "            else (\n"
            "                self._verify_epilogue.draft_tokens_buf\n"
            "                if self._verify_epilogue is not None\n"
            "                else None\n"
            "            )\n"
            "        )\n"
            "        return maybe_build_draft_sampler(\n"
            "            draft_model=self.draft_model,\n"
            "            gamma=_xts_eff_gamma,\n"
            "            max_bs=max(get_exec().graph.cuda_graph_config.decode.bs),\n"
            "            device=self.device,\n"
            "            tp_rank=self.model_runner.tp_rank,\n"
            "            tp_sync=self._tp_sync,\n"
            "            available_memory_gb=available_memory_gb,\n"
            "            confidence_fn=(\n"
            "                self._verify_planner.compute_confidence_tensor\n"
            "                if self._verify_planner.carries_confidence\n"
            "                else None\n"
            "            ),\n"
            "            out=_xts_out,\n"
            "        )\n"
        ),
    ),
    # Patch 37: Upgrade Phase 2 Context Recall hook site to widen superblock proposals,
    # sync TP=2 tier hints, sanitize multimodal vocab bounds, and run TVD=0 stochastic_sam_mix.
    PatchEntry(
        name="dspark_worker_v2_phase4_superblock_and_stochastic_recall",
        rel_path="srt/speculative/dspark_components/dspark_worker_v2.py",
        marker="XTS_DSPARK_PHASE4_SUPERBLOCK_RECALL",
        old=(
            "        from sglang.srt.speculative.dspark_components.dspark_recall import (  # XTS_DSPARK_CONTEXT_RECALL\n"
            "            DsparkContextRecall as _XtsDsparkRecall,\n"
            "            is_dspark_recall_enabled as _xts_recall_enabled,\n"
            "        )\n"
            "        if _xts_recall_enabled():\n"
            "            if getattr(self, \"_xts_recall\", None) is None:\n"
            "                self._xts_recall = _XtsDsparkRecall(\n"
            "                    gamma=self.gamma,\n"
            "                    device=draft_tokens.device,\n"
            "                    tp_rank=self.model_runner.tp_rank,\n"
            "                )\n"
            "            confidence = self._xts_recall.apply_proposal_override(\n"
            "                batch=batch,\n"
            "                draft_block_ids=draft_block_ids,\n"
            "                draft_tokens=draft_tokens,\n"
            "                confidence=confidence,\n"
            "                corrected_logits=draft_block.corrected_logits,\n"
            "                verify_epilogue=self._verify_executor.verify_epilogue,\n"
            "                bypass_draft=bool(locals().get(\"adaptive_dec\") is not None and adaptive_dec.bypass_draft),\n"
            "            )\n"
        ),
        new=(
            "        from sglang.srt.speculative.dspark_components.dspark_superblock import (  # XTS_DSPARK_PHASE4_SUPERBLOCK_RECALL XTS_DSPARK_CONTEXT_RECALL\n"
            "            record_gpu_superblock_hit_async as _xts_rec_sb_hit,\n"
            "            update_superblock_tier_hint as _xts_upd_sb_tier,\n"
            "            widen_proposal as _xts_widen_prop,\n"
            "        )\n"
            "        proposal, confidence, _xts_neural_gamma = _xts_widen_prop(\n"
            "            self, proposal, confidence, bs\n"
            "        )\n"
            "        draft_block_ids = proposal.draft_block_ids\n"
            "        draft_block = proposal.draft_block\n"
            "        draft_tokens = draft_block.draft_tokens\n"
            "        _xts_upd_sb_tier(\n"
            "            self,\n"
            "            bs,\n"
            "            tp_group=self.model_runner.tp_group,\n"
            "            tp_rank=self.model_runner.tp_rank,\n"
            "        )\n"
            "        from sglang.srt.speculative.dspark_components.dspark_recall import (\n"
            "            DsparkContextRecall as _XtsDsparkRecall,\n"
            "            is_dspark_recall_enabled as _xts_recall_enabled,\n"
            "        )\n"
            "        if _xts_recall_enabled():\n"
            "            if getattr(self, \"_xts_recall\", None) is None:\n"
            "                self._xts_recall = _XtsDsparkRecall(\n"
            "                    gamma=self.gamma,\n"
            "                    device=draft_tokens.device,\n"
            "                    max_token_id=getattr(\n"
            "                        self.target_worker.model_runner.model_config,\n"
            "                        \"vocab_size\",\n"
            "                        None,\n"
            "                    ),\n"
            "                    tp_rank=self.model_runner.tp_rank,\n"
            "                )\n"
            "            confidence = self._xts_recall.apply_proposal_override(\n"
            "                batch=batch,\n"
            "                draft_block_ids=draft_block_ids,\n"
            "                draft_tokens=draft_tokens,\n"
            "                confidence=confidence,\n"
            "                corrected_logits=draft_block.corrected_logits,\n"
            "                verify_epilogue=self._verify_executor.verify_epilogue,\n"
            "                bypass_draft=bool(locals().get(\"adaptive_dec\") is not None and adaptive_dec.bypass_draft),\n"
            "                neural_gamma=_xts_neural_gamma,\n"
            "                greedy_mask=getattr(draft_block, \"greedy_mask\", None),\n"
            "                temperatures=getattr(draft_block, \"temperatures\", None),\n"
            "            )\n"
            "            if (\n"
            "                _xts_neural_gamma is not None\n"
            "                and bs == 1\n"
            "                and self._xts_recall.last_override_mask is not None\n"
            "            ):\n"
            "                _xts_rec_sb_hit(\n"
            "                    self._xts_recall.last_override_mask[0],\n"
            "                    min_col=_xts_neural_gamma + 1,\n"
            "                    tp_rank=self.model_runner.tp_rank,\n"
            "                )\n"
        ),
    ),
    # Patch 38a: Pass planner & superblock tier hints into adaptive compact truncation.
    PatchEntry(
        name="dspark_planner_phase4_superblock_dinkelbach_adaptive",
        rel_path="srt/speculative/dspark_components/dspark_planner.py",
        marker="XTS_DSPARK_PHASE4_DINKELBACH_ADAPTIVE",
        old=(
            "            from sglang.srt.speculative.dspark_components.dspark_adaptive import maybe_truncate_compact_layout  # XTS_DSPARK_CONFIDENCE_TRUNCATE_ADAPTIVE\n"
            "            return maybe_truncate_compact_layout(\n"
            "                self._uniform_layout_cache[key_a],\n"
            "                confidence,\n"
            "                verify_num_draft_tokens=self.verify_num_draft_tokens,\n"
            "                tp_sync=getattr(self, \"_tp_sync\", None),\n"
            "                bypass_draft=bool(adaptive_dec.bypass_draft),\n"
            "                min_verify_len=int(getattr(self._schedule_cfg, \"min_verify_len\", 1)),\n"
            "                tp_rank=self._tp_rank,\n"
            "            )\n"
        ),
        new=(
            "            from sglang.srt.speculative.dspark_components.dspark_adaptive import maybe_truncate_compact_layout  # XTS_DSPARK_PHASE4_DINKELBACH_ADAPTIVE XTS_DSPARK_CONFIDENCE_TRUNCATE_ADAPTIVE\n"
            "            from sglang.srt.speculative.dspark_components.dspark_superblock import get_max_req_keep, get_tier_hint\n"
            "            return maybe_truncate_compact_layout(\n"
            "                self._uniform_layout_cache[key_a],\n"
            "                confidence,\n"
            "                verify_num_draft_tokens=self.verify_num_draft_tokens,\n"
            "                tp_sync=getattr(self, \"_tp_sync\", None),\n"
            "                bypass_draft=bool(adaptive_dec.bypass_draft),\n"
            "                min_verify_len=int(getattr(self._schedule_cfg, \"min_verify_len\", 1)),\n"
            "                tp_rank=self._tp_rank,\n"
            "                planner=self,\n"
            "                tier_hint=get_tier_hint(),\n"
            "                max_req_keep=get_max_req_keep(),\n"
            "            )\n"
        ),
    ),
    # Patch 38b: Pass planner & superblock tier hints into native compact truncation.
    PatchEntry(
        name="dspark_planner_phase4_superblock_dinkelbach_native",
        rel_path="srt/speculative/dspark_components/dspark_planner.py",
        marker="XTS_DSPARK_PHASE4_DINKELBACH_NATIVE",
        old=(
            "            from sglang.srt.speculative.dspark_components.dspark_adaptive import maybe_truncate_compact_layout  # XTS_DSPARK_CONFIDENCE_TRUNCATE_NATIVE\n"
            "            return maybe_truncate_compact_layout(\n"
            "                RaggedVerifyLayout.from_verify_lens_device(\n"
            "                    verify_lens=verify_lens, graph_num_tokens=graph_num_tokens\n"
            "                ),\n"
            "                confidence,\n"
            "                verify_num_draft_tokens=self.verify_num_draft_tokens,\n"
            "                tp_sync=getattr(self, \"_tp_sync\", None),\n"
            "                bypass_draft=False,\n"
            "                min_verify_len=int(getattr(self._schedule_cfg, \"min_verify_len\", 1)),\n"
            "                tp_rank=getattr(self, \"_tp_rank\", 0),\n"
            "            )\n"
        ),
        new=(
            "            from sglang.srt.speculative.dspark_components.dspark_adaptive import maybe_truncate_compact_layout  # XTS_DSPARK_PHASE4_DINKELBACH_NATIVE XTS_DSPARK_CONFIDENCE_TRUNCATE_NATIVE\n"
            "            from sglang.srt.speculative.dspark_components.dspark_superblock import get_max_req_keep, get_tier_hint\n"
            "            return maybe_truncate_compact_layout(\n"
            "                RaggedVerifyLayout.from_verify_lens_device(\n"
            "                    verify_lens=verify_lens, graph_num_tokens=graph_num_tokens\n"
            "                ),\n"
            "                confidence,\n"
            "                verify_num_draft_tokens=self.verify_num_draft_tokens,\n"
            "                tp_sync=getattr(self, \"_tp_sync\", None),\n"
            "                bypass_draft=False,\n"
            "                min_verify_len=int(getattr(self._schedule_cfg, \"min_verify_len\", 1)),\n"
            "                tp_rank=getattr(self, \"_tp_rank\", 0),\n"
            "                planner=self,\n"
            "                tier_hint=get_tier_hint(),\n"
            "                max_req_keep=get_max_req_keep(),\n"
            "            )\n"
        ),
    ),
    # Patch 39: Prune unused wide ragged-verify capture tiers when superblock is decoupled.
    PatchEntry(
        name="cuda_graph_runner_phase4_superblock_tiers",
        rel_path="srt/model_executor/runner/decode_cuda_graph_runner.py",
        marker="XTS_DSPARK_PHASE4_SUPERBLOCK_TIERS",
        old=(
            "        if policy is not None:\n"
            "            buckets.update(policy.extra_capture_token_tiers(max_tokens=max(buckets)))\n"
            "        out = sorted(buckets)\n"
        ),
        new=(
            "        _xts_extra = policy.extra_capture_token_tiers(max_tokens=max(buckets)) if policy is not None else []\n"
            "        from sglang.srt.speculative.dspark_components.dspark_superblock import (  # XTS_DSPARK_PHASE4_SUPERBLOCK_TIERS\n"
            "            filter_superblock_capture_buckets,\n"
            "        )\n"
            "        out = filter_superblock_capture_buckets(\n"
            "            sorted(buckets),\n"
            "            list(self.capture_bs),\n"
            "            int(self.captured_req_width),\n"
            "            extra_tiers=_xts_extra,\n"
            "            draft_hf_config=getattr(self.model_runner.model_config, \"hf_config\", None),\n"
            "        )\n"
        ),
    ),
    # ------------------------------------------------------------------
    # Phase 5 (2026-12-25): Unified A100 TieredSparseKV (GPU-Hot + DDR5-Cold)
    #   - DS41F-1214: 4x1M logical (4,194,304) with 128K GPU hot KV + 6.25 GiB/rank host
    #   - Qwen4-35B-A3B: 8x1M logical (8,388,608) with FP8+gs32 FP16s Indexer + 640K hot KV
    # All changes strictly gated on XTS_TIERED_KV=1 / XTS_QSA_INDEXER_KV_DTYPE /
    # XTS_DSV4_PREFILL_TRIM_WORKSPACE.
    # ------------------------------------------------------------------
    PatchEntry(
        name="pool_configurator_dsv4_tiered_kv",
        rel_path="srt/model_executor/pool_configurator.py",
        marker="XTS_TIERED_KV_DSV4_POOL_CFG",
        old=(
            "        if ratio in (1, 2):\n"
            "            return (self.kv_bytes + self.low_ratio_index_bytes) / ratio\n"
        ),
        new=(
            "        if ratio in (1, 2):\n"
            "            # XTS_TIERED_KV_DSV4_POOL_CFG: only FP4 indexer scales with logical tokens.\n"
            "            from sglang.kernels.ops.attention.tiered_sparse_kv import is_tiered_kv_enabled\n"
            "            if is_tiered_kv_enabled():\n"
            "                return self.low_ratio_index_bytes / ratio\n"
            "            return (self.kv_bytes + self.low_ratio_index_bytes) / ratio\n"
        ),
    ),
    PatchEntry(
        name="pool_configurator_dsv4_tiered_fixed_bytes",
        rel_path="srt/model_executor/pool_configurator.py",
        marker="XTS_TIERED_KV_DSV4_FIXED_BYTES",
        old=(
            "        swa_fixed_bytes = self._get_swa_fixed_bytes()\n"
            "        fixed_bytes = (\n"
            "            c128_state_fixed_bytes\n"
            "            + c2_state_fixed_bytes\n"
            "            + swa_fixed_bytes\n"
            "            + swa_ring_fixed_bytes\n"
            "            + c4_state_fixed_bytes\n"
            "        )\n"
        ),
        new=(
            "        swa_fixed_bytes = self._get_swa_fixed_bytes()\n"
            "        fixed_bytes = (\n"
            "            c128_state_fixed_bytes\n"
            "            + c2_state_fixed_bytes\n"
            "            + swa_fixed_bytes\n"
            "            + swa_ring_fixed_bytes\n"
            "            + c4_state_fixed_bytes\n"
            "        )\n"
            "        # XTS_TIERED_KV_DSV4_FIXED_BYTES: add fixed GPU hot KV + prefill staging.\n"
            "        from sglang.kernels.ops.attention.tiered_sparse_kv import (\n"
            "            get_tiered_kv_gpu_hot_tokens,\n"
            "            is_tiered_kv_enabled,\n"
            "        )\n"
            "        if is_tiered_kv_enabled():\n"
            "            _xts_hot_full = get_tiered_kv_gpu_hot_tokens(131072)\n"
            "            _xts_hot_fixed = 64 * 1024 * 1024\n"
            "            for _r, _layers in self.stage_owner_layers.items():\n"
            "                if _r in (1, 2) and _layers:\n"
            "                    _r_hot = max(page_size * 2, _xts_hot_full // _r)\n"
            "                    _xts_hot_fixed += int(_r_hot * self._get_paged_kv_bytes_per_token(_r) * len(_layers))\n"
            "            fixed_bytes += _xts_hot_fixed\n"
        ),
    ),
    PatchEntry(
        name="pool_configurator_qsa_tiered_kv",
        rel_path="srt/model_executor/pool_configurator.py",
        marker="XTS_TIERED_KV_QSA_POOL_CFG",
        old=(
            "    def calculate_pool_sizes(\n"
            "        self, available_bytes: int, page_size: int\n"
            "    ) -> MemoryPoolConfig:\n"
            "        available_bytes = max(available_bytes, 0)\n"
            "        max_total_num_tokens = (\n"
            "            available_bytes // self._cell_size\n"
            "            if self._cell_size\n"
            "            else self._zero_kv_max_tokens\n"
            "        )\n"
            "        max_total_num_tokens = max_total_num_tokens // page_size * page_size\n"
            "        return MemoryPoolConfig(max_total_num_tokens=max_total_num_tokens)\n"
        ),
        new=(
            "    def calculate_pool_sizes(\n"
            "        self, available_bytes: int, page_size: int\n"
            "    ) -> MemoryPoolConfig:\n"
            "        # XTS_TIERED_KV_QSA_POOL_CFG: decouple logical QSA token capacity from GPU VRAM.\n"
            "        from sglang.kernels.ops.attention.tiered_sparse_kv import (\n"
            "            get_tiered_kv_logical_tokens,\n"
            "            is_tiered_kv_enabled,\n"
            "        )\n"
            "        if is_tiered_kv_enabled() and getattr(self, \"_xts_is_qsa\", False):\n"
            "            _xts_logical = get_tiered_kv_logical_tokens(8 * 1024 * 1024)\n"
            "            _xts_logical = (_xts_logical // page_size) * page_size\n"
            "            return MemoryPoolConfig(max_total_num_tokens=_xts_logical)\n"
            "        available_bytes = max(available_bytes, 0)\n"
            "        max_total_num_tokens = (\n"
            "            available_bytes // self._cell_size\n"
            "            if self._cell_size\n"
            "            else self._zero_kv_max_tokens\n"
            "        )\n"
            "        max_total_num_tokens = max_total_num_tokens // page_size * page_size\n"
            "        return MemoryPoolConfig(max_total_num_tokens=max_total_num_tokens)\n"
        ),
    ),
    PatchEntry(
        name="pool_configurator_qsa_flag",
        rel_path="srt/model_executor/pool_configurator.py",
        marker="XTS_TIERED_KV_QSA_FLAG",
        old=(
            "        self._cell_size = self._compute_cell_size(kvc, num_layers)\n"
        ),
        new=(
            "        # XTS_TIERED_KV_QSA_FLAG\n"
            "        from sglang.srt.layers.attention.qsa.config import parse_qsa_profile as _xts_parse_qsa\n"
            "        self._xts_is_qsa = _xts_parse_qsa(kvc.model_config.hf_config) is not None\n"
            "        self._cell_size = self._compute_cell_size(kvc, num_layers)\n"
        ),
    ),
    PatchEntry(
        name="dsv4_memory_pool_tiered_kv_init",
        rel_path="srt/mem_cache/deepseek_v4_memory_pool.py",
        marker="XTS_TIERED_KV_DSV4_INIT",
        old=(
            "            for ratio, sources in low_ratio_sources.items():\n"
            "                self.kv_pools[ratio] = self._make_kv_pool(\n"
            "                    size=self.full_size // ratio,\n"
            "                    page_size=page_size // ratio,\n"
            "                    dtype=dtype,\n"
            "                    layer_num=len(sources),\n"
            "                    device=device,\n"
            "                    enable_memory_saver=enable_memory_saver,\n"
            "                    global_page_size=page_size,\n"
            "                    cls=kv_pool_cls,\n"
            "                    kv_layout=self.compressed_kv_layout(ratio),\n"
            "                )\n"
        ),
        new=(
            "            # XTS_TIERED_KV_DSV4_INIT: allocate compact GPU hot KV for ratio 1/2.\n"
            "            from sglang.kernels.ops.attention.tiered_sparse_kv import (\n"
            "                get_tiered_kv_gpu_hot_tokens,\n"
            "                is_tiered_kv_enabled,\n"
            "            )\n"
            "            _xts_tiered_on = is_tiered_kv_enabled()\n"
            "            for ratio, sources in low_ratio_sources.items():\n"
            "                _r_ps = page_size // ratio\n"
            "                if _xts_tiered_on:\n"
            "                    _r_sz = max(page_size * 2, get_tiered_kv_gpu_hot_tokens(131072) // ratio)\n"
            "                    _r_sz = ((_r_sz + _r_ps - 1) // _r_ps) * _r_ps\n"
            "                else:\n"
            "                    _r_sz = self.full_size // ratio\n"
            "                self.kv_pools[ratio] = self._make_kv_pool(\n"
            "                    size=_r_sz,\n"
            "                    page_size=_r_ps,\n"
            "                    dtype=dtype,\n"
            "                    layer_num=len(sources),\n"
            "                    device=device,\n"
            "                    enable_memory_saver=enable_memory_saver,\n"
            "                    global_page_size=page_size,\n"
            "                    cls=kv_pool_cls,\n"
            "                    kv_layout=self.compressed_kv_layout(ratio),\n"
            "                )\n"
        ),
    ),
    PatchEntry(
        name="dsv4_memory_pool_tiered_kv_mgr",
        rel_path="srt/mem_cache/deepseek_v4_memory_pool.py",
        marker="XTS_TIERED_KV_DSV4_MGR",
        old=(
            "        # HiCache and hardware backends still read these per-ratio attributes.\n"
            "        self.c4_kv_pool = self.kv_pools.get(4)\n"
        ),
        new=(
            "        # XTS_TIERED_KV_DSV4_MGR: attach host-pinned DDR5 pool aliasing GPU hot buffers.\n"
            "        self._xts_tiered_dsv4_mgr = None\n"
            "        if low_ratio_sources:\n"
            "            from sglang.kernels.ops.attention.tiered_sparse_kv import (\n"
            "                TieredDSV4KVManager,\n"
            "                get_tiered_kv_copy_ctas,\n"
            "                get_tiered_kv_cpu_threads,\n"
            "                get_tiered_kv_gpu_hot_tokens,\n"
            "                is_tiered_kv_enabled,\n"
            "            )\n"
            "            if is_tiered_kv_enabled():\n"
            "                _xts_layer_map = {}\n"
            "                for _lid in range(self._stage_start, self._stage_end):\n"
            "                    _r = self.compression_ratios[_lid]\n"
            "                    if _r in low_ratio_sources:\n"
            "                        _src = self.source_layer_of(_lid)\n"
            "                        _xts_layer_map[int(_lid)] = (_r, low_ratio_sources[_r].index(_src))\n"
            "                self._xts_tiered_dsv4_mgr = TieredDSV4KVManager(\n"
            "                    sources_by_ratio=low_ratio_sources,\n"
            "                    full_logical_size=self.full_size + page_size,\n"
            "                    gpu_hot_full_tokens=get_tiered_kv_gpu_hot_tokens(131072),\n"
            "                    page_size=page_size,\n"
            "                    device=device,\n"
            "                    register_cuda=True,\n"
            "                    cpu_threads=get_tiered_kv_cpu_threads(16),\n"
            "                    copy_ctas=get_tiered_kv_copy_ctas(4),\n"
            "                    external_hot_kv_by_ratio={\n"
            "                        r: self.kv_pools[r].kv_buffer for r in low_ratio_sources\n"
            "                    },\n"
            "                    hot_size_by_ratio={\n"
            "                        r: int(self.kv_pools[r].kv_buffer[0].shape[0]) * (page_size // r)\n"
            "                        for r in low_ratio_sources\n"
            "                    },\n"
            "                    layer_to_ratio_local=_xts_layer_map,\n"
            "                )\n"
            "        # HiCache and hardware backends still read these per-ratio attributes.\n"
            "        self.c4_kv_pool = self.kv_pools.get(4)\n"
        ),
    ),
    PatchEntry(
        name="dsv4_memory_pool_tiered_set_extra",
        rel_path="srt/mem_cache/deepseek_v4_memory_pool.py",
        marker="XTS_TIERED_KV_DSV4_SET_EXTRA",
        old=(
            "    def set_extra_key_buffer(\n"
            "        self,\n"
            "        layer_id: int,\n"
            "        loc: torch.Tensor,\n"
            "        cache_nope_fp8_rope_bf16_pack: NopeFp8RopeBf16Pack,\n"
            "    ) -> None:\n"
            "        _, compress_layer_id, compress_kv_pool = self.layer_mapping[layer_id]\n"
            "        assert compress_kv_pool is not None\n"
            "        compress_kv_pool.set_key_buffer(\n"
            "            compress_layer_id, loc, cache_nope_fp8_rope_bf16_pack\n"
            "        )\n"
        ),
        new=(
            "    def set_extra_key_buffer(\n"
            "        self,\n"
            "        layer_id: int,\n"
            "        loc: torch.Tensor,\n"
            "        cache_nope_fp8_rope_bf16_pack: NopeFp8RopeBf16Pack,\n"
            "    ) -> None:\n"
            "        # XTS_TIERED_KV_DSV4_SET_EXTRA\n"
            "        _t_mgr = getattr(self, \"_xts_tiered_dsv4_mgr\", None)\n"
            "        if _t_mgr is not None and _t_mgr.handles_layer(layer_id):\n"
            "            import torch.nn.functional as _xts_F\n"
            "            _t_pool, _t_lid = _t_mgr.get_ratio_pool(layer_id)\n"
            "            _val = torch.cat(\n"
            "                [\n"
            "                    cache_nope_fp8_rope_bf16_pack.k_nope_fp8.view(torch.uint8),\n"
            "                    cache_nope_fp8_rope_bf16_pack.k_rope_bf16.view(torch.uint8),\n"
            "                ],\n"
            "                dim=-1,\n"
            "            )\n"
            "            _sc = cache_nope_fp8_rope_bf16_pack.scale_k_nope_ue8m0.view(torch.uint8)\n"
            "            if _sc.shape[-1] == 7:\n"
            "                _sc = _xts_F.pad(_sc, (0, 1))\n"
            "            _t_pool.write_pack(_t_lid, loc, _val, _sc, is_prefill=(loc.numel() > 64))\n"
            "            return\n"
            "        _, compress_layer_id, compress_kv_pool = self.layer_mapping[layer_id]\n"
            "        assert compress_kv_pool is not None\n"
            "        compress_kv_pool.set_key_buffer(\n"
            "            compress_layer_id, loc, cache_nope_fp8_rope_bf16_pack\n"
            "        )\n"
        ),
    ),
    PatchEntry(
        name="dsv4_memory_pool_tiered_set_extra_fused",
        rel_path="srt/mem_cache/deepseek_v4_memory_pool.py",
        marker="XTS_TIERED_KV_DSV4_SET_EXTRA_FUSED",
        old=(
            "        return compress_kv_pool.set_key_buffer_fused(\n"
            "            compress_layer_id, loc, cache_k, freqs_cis\n"
            "        )\n"
        ),
        new=(
            "        # XTS_TIERED_KV_DSV4_SET_EXTRA_FUSED\n"
            "        _t_mgr = getattr(self, \"_xts_tiered_dsv4_mgr\", None)\n"
            "        if _t_mgr is not None and _t_mgr.handles_layer(layer_id):\n"
            "            _t_pool, _t_lid = _t_mgr.get_ratio_pool(layer_id)\n"
            "            def _xts_store_fn(_hot_ids, _sub_k, _sub_f):\n"
            "                compress_kv_pool.set_key_buffer_fused(\n"
            "                    compress_layer_id, _hot_ids, _sub_k, _sub_f\n"
            "                )\n"
            "            return _t_pool.write_fused(\n"
            "                _t_lid, loc, cache_k, _xts_store_fn, freqs_cis=freqs_cis,\n"
            "                is_prefill=(loc.numel() > 64),\n"
            "            )\n"
            "        return compress_kv_pool.set_key_buffer_fused(\n"
            "            compress_layer_id, loc, cache_k, freqs_cis\n"
            "        )\n"
        ),
    ),
    PatchEntry(
        name="dsv4_backend_tiered_decode_compress",
        rel_path="srt/layers/attention/deepseek_v4_backend.py",
        marker="XTS_TIERED_KV_DSV4_DECODE_COMPRESS",
        old=(
            "        if layer.compress_ratio == 1:\n"
            "            # At ratio 1, c1_out_loc equals the int64 raw_out_loc supplied by the scheduler.\n"
            "            latent = c1_decode_norm_rope_store(\n"
            "                compressor.wkv(x),\n"
            "                compressor.norm.weight.data,\n"
            "                pos,\n"
            "                core.raw_out_loc,\n"
            "                compressor.norm.eps,\n"
            "                freqs_cis,\n"
            "                kv_cache,\n"
            "                page_size=page_size,\n"
            "                layout=kv_layout,\n"
            "            )\n"
            "            out_loc = core.c1_out_loc\n"
            "        else:\n"
            "            # CompressStatePool stores each request's pending pairs in a position ring.\n"
            "            # KVAndScore rows use | kv | score |, addressed as req * ring_size + pos % ring_size.\n"
            "            state = pool.get_attention_compress_states(layer_id)\n"
            "            latent = c2_decode_norm_rope_store(\n"
            "                compressor.project_fused(x),\n"
            "                state.kv_score_buffer.kv_score,\n"
            "                compressor.norm.weight.data,\n"
            "                pos,\n"
            "                req,\n"
            "                core.raw_out_loc,\n"
            "                compressor.norm.eps,\n"
            "                freqs_cis,\n"
            "                kv_cache,\n"
            "                page_size=page_size,\n"
            "                ring_size=state.ring_size,\n"
            "                draft_len=draft_len,\n"
            "                layout=kv_layout,\n"
            "            )\n"
            "            out_loc = core.c2_out_loc\n"
        ),
        new=(
            "        # XTS_TIERED_KV_DSV4_DECODE_COMPRESS: route decode fused writes via hot pool + UVA wt.\n"
            "        _t_mgr = getattr(pool, \"_xts_tiered_dsv4_mgr\", None)\n"
            "        _t_active = _t_mgr is not None and _t_mgr.handles_layer(layer_id)\n"
            "        if layer.compress_ratio == 1:\n"
            "            _c1_loc = core.raw_out_loc\n"
            "            _t_alloc_in = _t_hot = _t_pool = _t_lid = _t_ext = None\n"
            "            if _t_active:\n"
            "                from sglang.kernels.ops.attention.tiered_sparse_kv import load_sm80_tiered_kv_ext\n"
            "                _t_pool, _t_lid = _t_mgr.get_ratio_pool(layer_id)\n"
            "                _t_tbl = _t_pool.slot_tables[_t_lid]\n"
            "                _t_ext = load_sm80_tiered_kv_ext(required=True)\n"
            "                _raw_i32 = core.raw_out_loc.to(torch.int32)\n"
            "                _t_alloc_in = torch.where(_raw_i32 > 0, _raw_i32, torch.full_like(_raw_i32, -1))\n"
            "                _t_hot = torch.empty_like(_t_alloc_in)\n"
            "                _t_ext.alloc_write_slots(\n"
            "                    _t_alloc_in, _t_hot, _t_tbl.logical_to_hot, _t_tbl.hot_to_logical,\n"
            "                    _t_tbl.hot_epoch, _t_tbl.clock_state, 0, _t_tbl.min_evictable_hot,\n"
            "                )\n"
            "                _c1_loc = torch.where(_raw_i32 > 0, _t_hot, torch.zeros_like(_t_hot)).to(core.raw_out_loc.dtype)\n"
            "            # At ratio 1, c1_out_loc equals the int64 raw_out_loc supplied by the scheduler.\n"
            "            latent = c1_decode_norm_rope_store(\n"
            "                compressor.wkv(x),\n"
            "                compressor.norm.weight.data,\n"
            "                pos,\n"
            "                _c1_loc,\n"
            "                compressor.norm.eps,\n"
            "                freqs_cis,\n"
            "                kv_cache,\n"
            "                page_size=page_size,\n"
            "                layout=kv_layout,\n"
            "            )\n"
            "            if _t_active:\n"
            "                from sglang.kernels.ops.attention.tiered_sparse_kv import DSV4_HOST_STRIDE\n"
            "                _t_ext.write_through_dsv4_uva(\n"
            "                    _t_pool.hot_kv_u8[_t_lid], _t_pool.host_u8[_t_lid],\n"
            "                    _t_alloc_in, _t_hot, DSV4_HOST_STRIDE, _t_pool.hot_page_size,\n"
            "                )\n"
            "            out_loc = core.c1_out_loc\n"
            "        else:\n"
            "            _c2_raw_loc = core.raw_out_loc\n"
            "            _t_alloc_in = _t_hot = _t_pool = _t_lid = _t_ext = None\n"
            "            if _t_active:\n"
            "                from sglang.kernels.ops.attention.tiered_sparse_kv import load_sm80_tiered_kv_ext\n"
            "                _t_pool, _t_lid = _t_mgr.get_ratio_pool(layer_id)\n"
            "                _t_tbl = _t_pool.slot_tables[_t_lid]\n"
            "                _t_ext = load_sm80_tiered_kv_ext(required=True)\n"
            "                _c2_i32 = core.c2_out_loc.to(torch.int32)\n"
            "                _t_alloc_in = torch.where(_c2_i32 > 0, _c2_i32, torch.full_like(_c2_i32, -1))\n"
            "                _t_hot = torch.empty_like(_t_alloc_in)\n"
            "                _t_ext.alloc_write_slots(\n"
            "                    _t_alloc_in, _t_hot, _t_tbl.logical_to_hot, _t_tbl.hot_to_logical,\n"
            "                    _t_tbl.hot_epoch, _t_tbl.clock_state, 0, _t_tbl.min_evictable_hot,\n"
            "                )\n"
            "                _c2_raw_loc = torch.where(\n"
            "                    _c2_i32 > 0,\n"
            "                    _t_hot.to(core.raw_out_loc.dtype) * 2 + (core.raw_out_loc & 1),\n"
            "                    core.raw_out_loc,\n"
            "                )\n"
            "            # CompressStatePool stores each request's pending pairs in a position ring.\n"
            "            # KVAndScore rows use | kv | score |, addressed as req * ring_size + pos % ring_size.\n"
            "            state = pool.get_attention_compress_states(layer_id)\n"
            "            latent = c2_decode_norm_rope_store(\n"
            "                compressor.project_fused(x),\n"
            "                state.kv_score_buffer.kv_score,\n"
            "                compressor.norm.weight.data,\n"
            "                pos,\n"
            "                req,\n"
            "                _c2_raw_loc,\n"
            "                compressor.norm.eps,\n"
            "                freqs_cis,\n"
            "                kv_cache,\n"
            "                page_size=page_size,\n"
            "                ring_size=state.ring_size,\n"
            "                draft_len=draft_len,\n"
            "                layout=kv_layout,\n"
            "            )\n"
            "            if _t_active:\n"
            "                from sglang.kernels.ops.attention.tiered_sparse_kv import DSV4_HOST_STRIDE\n"
            "                _t_ext.write_through_dsv4_uva(\n"
            "                    _t_pool.hot_kv_u8[_t_lid], _t_pool.host_u8[_t_lid],\n"
            "                    _t_alloc_in, _t_hot, DSV4_HOST_STRIDE, _t_pool.hot_page_size,\n"
            "                )\n"
            "            out_loc = core.c2_out_loc\n"
        ),
    ),
    PatchEntry(
        name="dsv4_backend_tiered_kv_decode",
        rel_path="srt/layers/attention/deepseek_v4_backend.py",
        marker="XTS_TIERED_KV_DSV4_DECODE_SWAP",
        old=(
            "            elif torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 8:\n"
            "                # XTS_A100_SM80_DECODE\n"
            "                from sglang.kernels.ops.attention.sm80_sparse_mla import (\n"
            "                    flash_mla_with_kvcache_sm80,\n"
            "                )\n"
        ),
        new=(
            "            elif torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 8:\n"
            "                # XTS_A100_SM80_DECODE\n"
            "                from sglang.kernels.ops.attention.sm80_sparse_mla import (\n"
            "                    flash_mla_with_kvcache_sm80,\n"
            "                )\n"
            "                # XTS_TIERED_KV_DSV4_DECODE_SWAP: CUDA-Graph-native 2D/3D CLOCK + UVA swap-in.\n"
            "                # Placed AFTER _forward_prefill_sparse so chunked prefill never triggers decode swaps.\n"
            "                _t_mgr = getattr(token_to_kv_pool, \"_xts_tiered_dsv4_mgr\", None)\n"
            "                if _t_mgr is not None and _t_mgr.handles_layer(layer_id) and extra_indices is not None:\n"
            "                    _t_pool, _t_lid = _t_mgr.get_ratio_pool(layer_id)\n"
            "                    _, _t_hot_idx = _t_pool.resolve_and_swap_decode(\n"
            "                        _t_lid, extra_indices, topk_lengths=extra_topk_lengths\n"
            "                    )\n"
            "                    extra_indices = (\n"
            "                        _t_hot_idx if _t_hot_idx.dtype == extra_indices.dtype else _t_hot_idx.to(extra_indices.dtype)\n"
            "                    )\n"
        ),
    ),
    PatchEntry(
        name="dsv4_backend_tiered_kv_prefill",
        rel_path="srt/layers/attention/deepseek_v4_backend.py",
        marker="XTS_TIERED_KV_DSV4_PREFILL_GATHER",
        old=(
            "        if compressed_slice is not None:\n"
            "            dequantize_k_cache_paged(\n"
            "                extra_k_cache,\n"
            "                flat_token_ids,\n"
            "                page_size=extra_page_size,\n"
            "                out=compressed_slice,\n"
            "                layout=token_to_kv_pool.get_extra_key_layout(layer_id),\n"
            "            )\n"
        ),
        new=(
            "        if compressed_slice is not None:\n"
            "            # XTS_TIERED_KV_DSV4_PREFILL_GATHER: CPU OpenMP gather cold tokens + single DMA.\n"
            "            _t_mgr = getattr(token_to_kv_pool, \"_xts_tiered_dsv4_mgr\", None)\n"
            "            if _t_mgr is not None and _t_mgr.handles_layer(layer_id):\n"
            "                _t_pool, _t_lid = _t_mgr.get_ratio_pool(layer_id)\n"
            "                _n_comp = int(flat_token_ids.shape[0])\n"
            "                if _n_comp > 0:\n"
            "                    _v_u8, _s_u8 = _t_pool.gather_prefill_raw_v4(_t_lid, flat_token_ids)\n"
            "                    _n_pages = (_n_comp + extra_page_size - 1) // extra_page_size\n"
            "                    _pad_n = _n_pages * extra_page_size\n"
            "                    _page_bytes = int(extra_k_cache.view(torch.uint8).shape[-1])\n"
            "                    _virt_buf = torch.zeros((_n_pages, _page_bytes), dtype=torch.uint8, device=_v_u8.device)\n"
            "                    if _pad_n > _n_comp:\n"
            "                        _v_pad = torch.zeros((_pad_n, 576), dtype=torch.uint8, device=_v_u8.device)\n"
            "                        _s_pad = torch.zeros((_pad_n, 8), dtype=torch.uint8, device=_s_u8.device)\n"
            "                        _v_pad[:_n_comp] = _v_u8\n"
            "                        _s_pad[:_n_comp] = _s_u8\n"
            "                    else:\n"
            "                        _v_pad, _s_pad = _v_u8, _s_u8\n"
            "                    _virt_buf[:, : extra_page_size * 576] = _v_pad.view(_n_pages, extra_page_size * 576)\n"
            "                    _virt_buf[:, extra_page_size * 576 : extra_page_size * 584] = _s_pad.view(_n_pages, extra_page_size * 8)\n"
            "                    _virt_ids = torch.arange(_n_comp, dtype=torch.int32, device=_v_u8.device)\n"
            "                    dequantize_k_cache_paged(\n"
            "                        _virt_buf,\n"
            "                        _virt_ids,\n"
            "                        page_size=extra_page_size,\n"
            "                        out=compressed_slice,\n"
            "                        layout=token_to_kv_pool.get_extra_key_layout(layer_id),\n"
            "                    )\n"
            "            else:\n"
            "                dequantize_k_cache_paged(\n"
            "                    extra_k_cache,\n"
            "                    flat_token_ids,\n"
            "                    page_size=extra_page_size,\n"
            "                    out=compressed_slice,\n"
            "                    layout=token_to_kv_pool.get_extra_key_layout(layer_id),\n"
            "                )\n"
        ),
    ),
    PatchEntry(
        name="dsv4_backend_prefill_trim_workspace",
        rel_path="srt/layers/attention/deepseek_v4_backend.py",
        marker="XTS_DSV4_PREFILL_TRIM_WORKSPACE_CALL",
        old=(
            "        o, _, _ = flash_mla_sparse_fwd(\n"
            "            q=q_flat,\n"
            "            kv=kv,\n"
            "            indices=combined_indices.unsqueeze(1),\n"
            "            sm_scale=self.softmax_scale,\n"
            "            d_v=self.head_dim_v,\n"
            "            attn_sink=attn_sink,\n"
            "            topk_length=combined_lens,\n"
            "        )\n"
            "        return o\n"
        ),
        new=(
            "        o, _, _ = flash_mla_sparse_fwd(\n"
            "            q=q_flat,\n"
            "            kv=kv,\n"
            "            indices=combined_indices.unsqueeze(1),\n"
            "            sm_scale=self.softmax_scale,\n"
            "            d_v=self.head_dim_v,\n"
            "            attn_sink=attn_sink,\n"
            "            topk_length=combined_lens,\n"
            "        )\n"
            "        # XTS_DSV4_PREFILL_TRIM_WORKSPACE_CALL\n"
            "        import os as _xts_os\n"
            "        if _xts_os.environ.get(\"XTS_DSV4_PREFILL_TRIM_WORKSPACE\", \"0\") == \"1\":\n"
            "            self.sparse_prefill_workspace.maybe_trim(\n"
            "                keep_tokens=int(_xts_os.environ.get(\"XTS_DSV4_PREFILL_TRIM_KEEP\", \"16384\"))\n"
            "            )\n"
            "        return o\n"
        ),
    ),
    PatchEntry(
        name="dsv4_sparse_prefill_trim_method",
        rel_path="srt/layers/attention/dsv4/sparse_prefill_utils.py",
        marker="XTS_DSV4_PREFILL_TRIM_METHOD",
        old=(
            "        return self._buffer[:num_tokens]\n"
            "\n"
            "\n"
            "def combined_topk_width(topk: int, window_size: int) -> int:\n"
        ),
        new=(
            "        return self._buffer[:num_tokens]\n"
            "\n"
            "    def maybe_trim(self, keep_tokens: int = 16384) -> None:\n"
            "        # XTS_DSV4_PREFILL_TRIM_METHOD: release oversized prefill scratch back to allocator.\n"
            "        if self._buffer is not None and int(self._buffer.shape[0]) > int(keep_tokens):\n"
            "            self._buffer = None\n"
            "\n"
            "\n"
            "def combined_topk_width(topk: int, window_size: int) -> int:\n"
        ),
    ),
    PatchEntry(
        name="qsa_kv_pool_fp8_bytes_per_token",
        rel_path="srt/mem_cache/qsa_kv_pool.py",
        marker="XTS_QSA_FP8_BYTES_PER_TOKEN",
        old=(
            "        index_k_bytes = _index_k_bytes(\n"
            "            kv_heads=kv_heads, head_dim=head_dim, dtype=cls.index_state_dtype\n"
            "        )\n"
            "        return index_k_bytes // compress_ratio * num_layers\n"
        ),
        new=(
            "        # XTS_QSA_FP8_BYTES_PER_TOKEN\n"
            "        from sglang.kernels.ops.attention.tiered_sparse_kv import (\n"
            "            QSA_INDEXER_GROUP_SIZE,\n"
            "            get_qsa_indexer_kv_dtype,\n"
            "        )\n"
            "        if get_qsa_indexer_kv_dtype() == \"fp8_e4m3\":\n"
            "            index_k_bytes = kv_heads * (head_dim + (head_dim // QSA_INDEXER_GROUP_SIZE) * 2)\n"
            "        else:\n"
            "            index_k_bytes = _index_k_bytes(\n"
            "                kv_heads=kv_heads, head_dim=head_dim, dtype=cls.index_state_dtype\n"
            "            )\n"
            "        return index_k_bytes // compress_ratio * num_layers\n"
        ),
    ),
    PatchEntry(
        name="qsa_kv_pool_tiered_init_and_fp8_indexer",
        rel_path="srt/mem_cache/qsa_kv_pool.py",
        marker="XTS_TIERED_KV_QSA_INIT",
        old=(
            "        self.qsa_key_state_buffer_pool = []\n"
            "        self.qsa_compressed_k_buffer_pool = []\n"
            "        self.qsa_rope_position_buffer = torch.empty(0)\n"
            "        super().__init__(\n"
            "            size=size,\n"
        ),
        new=(
            "        # XTS_TIERED_KV_QSA_INIT: allocate only GPU hot KV in full_kv_pool.\n"
            "        from sglang.kernels.ops.attention.tiered_sparse_kv import (\n"
            "            get_qsa_indexer_kv_dtype,\n"
            "            get_tiered_kv_gpu_hot_tokens,\n"
            "            is_tiered_kv_enabled,\n"
            "        )\n"
            "        self._xts_tiered_qsa_mgr = None\n"
            "        self.qsa_compressed_scale_flat = None\n"
            "        self.qsa_compressed_k_scale_buffer_pool = None\n"
            "        self._xts_qsa_indexer_fp8 = get_qsa_indexer_kv_dtype() == \"fp8_e4m3\"\n"
            "        _xts_logical_size = int(size)\n"
            "        _xts_hot_size = _xts_logical_size\n"
            "        if is_tiered_kv_enabled():\n"
            "            _xts_hot_size = min(_xts_logical_size, get_tiered_kv_gpu_hot_tokens(655360))\n"
            "            _xts_hot_size = max(page_size * 2, (_xts_hot_size // page_size) * page_size)\n"
            "        self.qsa_key_state_buffer_pool = []\n"
            "        self.qsa_compressed_k_buffer_pool = []\n"
            "        self.qsa_rope_position_buffer = torch.empty(0)\n"
            "        super().__init__(\n"
            "            size=_xts_hot_size,\n"
        ),
    ),
    PatchEntry(
        name="qsa_kv_pool_restore_logical_and_attach_mgr",
        rel_path="srt/mem_cache/qsa_kv_pool.py",
        marker="XTS_TIERED_KV_QSA_MGR",
        old=(
            "            self.qsa_compressed_flat = torch.zeros(\n"
            "                (\n"
            "                    len(full_attention_layer_ids),\n"
            "                    self.qsa_compressed_capacity\n"
            "                    * self.qsa_index_kv_heads\n"
            "                    * self.qsa_index_head_dim,\n"
            "                ),\n"
            "                dtype=self.index_state_dtype,\n"
            "                device=device,\n"
            "            )\n"
            "        self.qsa_compressed_k_buffer_pool = [\n"
            "            self.qsa_compressed_flat[layer_offset].view(\n"
            "                self.qsa_compressed_capacity,\n"
            "                self.qsa_index_kv_heads,\n"
            "                self.qsa_index_head_dim,\n"
            "            )\n"
            "            for layer_offset in range(len(full_attention_layer_ids))\n"
            "        ]\n"
        ),
        new=(
            "            # XTS_TIERED_KV_QSA_MGR: FP8+gs32 FP16s compressed K + DDR5 cold KV manager.\n"
            "            from sglang.kernels.ops.attention.tiered_sparse_kv import (\n"
            "                QSA_INDEXER_GROUP_SIZE,\n"
            "                TieredQSAKVManager,\n"
            "                get_tiered_kv_copy_ctas,\n"
            "                get_tiered_kv_cpu_threads,\n"
            "                is_tiered_kv_enabled,\n"
            "            )\n"
            "            _xts_comp_dtype = torch.uint8 if self._xts_qsa_indexer_fp8 else self.index_state_dtype\n"
            "            self.qsa_compressed_flat = torch.zeros(\n"
            "                (\n"
            "                    len(full_attention_layer_ids),\n"
            "                    self.qsa_compressed_capacity\n"
            "                    * self.qsa_index_kv_heads\n"
            "                    * self.qsa_index_head_dim,\n"
            "                ),\n"
            "                dtype=_xts_comp_dtype,\n"
            "                device=device,\n"
            "            )\n"
            "            if self._xts_qsa_indexer_fp8:\n"
            "                _xts_ng = self.qsa_index_head_dim // QSA_INDEXER_GROUP_SIZE\n"
            "                self.qsa_compressed_scale_flat = torch.zeros(\n"
            "                    (\n"
            "                        len(full_attention_layer_ids),\n"
            "                        self.qsa_compressed_capacity,\n"
            "                        self.qsa_index_kv_heads,\n"
            "                        _xts_ng,\n"
            "                    ),\n"
            "                    dtype=torch.float16,\n"
            "                    device=device,\n"
            "                )\n"
            "        self.qsa_compressed_k_buffer_pool = [\n"
            "            self.qsa_compressed_flat[layer_offset].view(\n"
            "                self.qsa_compressed_capacity,\n"
            "                self.qsa_index_kv_heads,\n"
            "                self.qsa_index_head_dim,\n"
            "            )\n"
            "            for layer_offset in range(len(full_attention_layer_ids))\n"
            "        ]\n"
            "        if self.qsa_compressed_scale_flat is not None:\n"
            "            self.qsa_compressed_k_scale_buffer_pool = [\n"
            "                self.qsa_compressed_scale_flat[layer_offset]\n"
            "                for layer_offset in range(len(full_attention_layer_ids))\n"
            "            ]\n"
            "        self.size = _xts_logical_size\n"
            "        if is_tiered_kv_enabled():\n"
            "            _xts_actual_hot = int(self.full_kv_pool.k_buffer[0].shape[0])\n"
            "            self._xts_tiered_qsa_mgr = TieredQSAKVManager(\n"
            "                num_layers=len(full_attention_layer_ids),\n"
            "                logical_tokens=state_size,\n"
            "                gpu_hot_tokens=_xts_actual_hot,\n"
            "                num_kv_heads=head_num,\n"
            "                head_dim=head_dim,\n"
            "                elem_bytes=self.full_kv_pool.k_buffer[0].element_size(),\n"
            "                device=device,\n"
            "                register_cuda=True,\n"
            "                cpu_threads=get_tiered_kv_cpu_threads(4),\n"
            "                copy_ctas=get_tiered_kv_copy_ctas(4),\n"
            "                external_hot_k=self.full_kv_pool.k_buffer,\n"
            "                external_hot_v=self.full_kv_pool.v_buffer,\n"
            "            )\n"
        ),
    ),
    PatchEntry(
        name="qsa_kv_pool_fp8_methods_and_set_kv",
        rel_path="srt/mem_cache/qsa_kv_pool.py",
        marker="XTS_QSA_FP8_SCALE_METHODS",
        old=(
            "    def set_qsa_compressed_k_buffer(\n"
            "        self, layer_id: int, loc: torch.Tensor, compressed_k: torch.Tensor\n"
            "    ) -> None:\n"
            "        buffer = self.get_qsa_compressed_k_buffer(layer_id)\n"
            "        buffer[loc.long()] = compressed_k.to(buffer.dtype)\n"
        ),
        new=(
            "    def get_qsa_compressed_k_scale_buffer(self, layer_id: int) -> Optional[torch.Tensor]:\n"
            "        # XTS_QSA_FP8_SCALE_METHODS\n"
            "        if self.qsa_compressed_k_scale_buffer_pool is None:\n"
            "            return None\n"
            "        return self.qsa_compressed_k_scale_buffer_pool[\n"
            "            self._transfer_full_attention_id(layer_id)\n"
            "        ]\n"
            "\n"
            "    def set_kv_buffer(\n"
            "        self,\n"
            "        layer,\n"
            "        loc: torch.Tensor,\n"
            "        cache_k: torch.Tensor,\n"
            "        cache_v: torch.Tensor,\n"
            "        k_scale: Optional[float] = None,\n"
            "        v_scale: Optional[float] = None,\n"
            "    ) -> None:\n"
            "        _t_mgr = getattr(self, \"_xts_tiered_qsa_mgr\", None)\n"
            "        if _t_mgr is None:\n"
            "            return super().set_kv_buffer(layer, loc, cache_k, cache_v, k_scale, v_scale)\n"
            "        if k_scale is not None:\n"
            "            cache_k = cache_k / k_scale\n"
            "        if v_scale is not None:\n"
            "            cache_v = cache_v / v_scale\n"
            "        if cache_k.dtype != self.dtype:\n"
            "            cache_k = cache_k.to(self.dtype)\n"
            "        if cache_v.dtype != self.dtype:\n"
            "            cache_v = cache_v.to(self.dtype)\n"
            "        _t_mgr.write_kv(\n"
            "            self._transfer_full_attention_id(layer.layer_id),\n"
            "            loc,\n"
            "            cache_k,\n"
            "            cache_v,\n"
            "            is_prefill=(not torch.cuda.is_current_stream_capturing() and loc.numel() > 128),\n"
            "        )\n"
            "\n"
            "    def set_qsa_compressed_k_buffer(\n"
            "        self, layer_id: int, loc: torch.Tensor, compressed_k: torch.Tensor\n"
            "    ) -> None:\n"
            "        buffer = self.get_qsa_compressed_k_buffer(layer_id)\n"
            "        scale_buf = self.get_qsa_compressed_k_scale_buffer(layer_id)\n"
            "        if scale_buf is not None:\n"
            "            from sglang.kernels.ops.attention.tiered_sparse_kv import qsa_indexer_write_fp8\n"
            "            qsa_indexer_write_fp8(buffer, scale_buf, loc, compressed_k)\n"
            "            return\n"
            "        buffer[loc.long()] = compressed_k.to(buffer.dtype)\n"
        ),
    ),
    PatchEntry(
        name="qsa_kv_pool_size_bytes_scale",
        rel_path="srt/mem_cache/qsa_kv_pool.py",
        marker="XTS_QSA_SIZE_BYTES_SCALE",
        old=(
            "            + self.qsa_rope_position_buffer.numel() * 8\n"
            "        )\n"
        ),
        new=(
            "            # XTS_QSA_SIZE_BYTES_SCALE\n"
            "            + (\n"
            "                self.qsa_compressed_scale_flat.numel() * self.qsa_compressed_scale_flat.element_size()\n"
            "                if getattr(self, \"qsa_compressed_scale_flat\", None) is not None\n"
            "                else 0\n"
            "            )\n"
            "            + self.qsa_rope_position_buffer.numel() * 8\n"
            "        )\n"
        ),
    ),
    PatchEntry(
        name="qsa_indexer_disable_fused_when_fp8",
        rel_path="srt/layers/attention/qsa/qsa_indexer.py",
        marker="XTS_QSA_INDEXER_DISABLE_FUSED_FP8",
        old=(
            "    def _use_fused_compress(self, pool) -> bool:\n"
            "        return getattr(\n"
            "            pool, \"qsa_rope_position_buffer\", None\n"
            "        ) is not None and self._use_fused_prep(\n"
            "            pool.get_qsa_key_state_buffer(self.layer_id)\n"
            "        )\n"
        ),
        new=(
            "    def _use_fused_compress(self, pool) -> bool:\n"
            "        # XTS_QSA_INDEXER_DISABLE_FUSED_FP8\n"
            "        if pool.get_qsa_compressed_k_buffer(self.layer_id).dtype == torch.uint8:\n"
            "            return False\n"
            "        return getattr(\n"
            "            pool, \"qsa_rope_position_buffer\", None\n"
            "        ) is not None and self._use_fused_prep(\n"
            "            pool.get_qsa_key_state_buffer(self.layer_id)\n"
            "        )\n"
        ),
    ),
    PatchEntry(
        name="qsa_indexer_decode_fp8_mqa",
        rel_path="srt/layers/attention/qsa/qsa_indexer.py",
        marker="XTS_QSA_INDEXER_DECODE_FP8_MQA",
        old=(
            "    def select_decode_tokens(\n"
            "        self,\n"
            "        q: torch.Tensor,\n"
            "        compressed_cache: torch.Tensor,\n"
            "        compressed_page_table: torch.Tensor,\n"
            "        compressed_lengths: torch.Tensor,\n"
            "        max_model_len: int,\n"
            "        query_positions: torch.Tensor,\n"
            "        sequence_lengths: torch.Tensor,\n"
            "    ) -> torch.Tensor:\n"
            "        logits = qsa_mqa_decode(\n"
            "            q,\n"
            "            compressed_cache,\n"
            "            compressed_page_table,\n"
            "            compressed_lengths,\n"
            "            max_model_len,\n"
            "        )\n"
        ),
        new=(
            "    def select_decode_tokens(\n"
            "        self,\n"
            "        q: torch.Tensor,\n"
            "        compressed_cache: torch.Tensor,\n"
            "        compressed_page_table: torch.Tensor,\n"
            "        compressed_lengths: torch.Tensor,\n"
            "        max_model_len: int,\n"
            "        query_positions: torch.Tensor,\n"
            "        sequence_lengths: torch.Tensor,\n"
            "        compressed_scale_cache: Optional[torch.Tensor] = None,\n"
            "    ) -> torch.Tensor:\n"
            "        # XTS_QSA_INDEXER_DECODE_FP8_MQA: SM80 race-free FP8+gs32 FP16s decode scoring.\n"
            "        if compressed_scale_cache is not None:\n"
            "            from sglang.kernels.ops.attention.tiered_sparse_kv import qsa_mqa_decode_fp8\n"
            "            logits = qsa_mqa_decode_fp8(\n"
            "                q,\n"
            "                compressed_cache,\n"
            "                compressed_scale_cache,\n"
            "                compressed_page_table,\n"
            "                compressed_lengths,\n"
            "                max_model_len,\n"
            "            )\n"
            "        else:\n"
            "            logits = qsa_mqa_decode(\n"
            "                q,\n"
            "                compressed_cache,\n"
            "                compressed_page_table,\n"
            "                compressed_lengths,\n"
            "                max_model_len,\n"
            "            )\n"
        ),
    ),
    PatchEntry(
        name="qsa_indexer_forward_pass_scale_cache",
        rel_path="srt/layers/attention/qsa/qsa_indexer.py",
        marker="XTS_QSA_INDEXER_PASS_SCALE_CACHE",
        old=(
            "            return self.select_decode_tokens(\n"
            "                q,\n"
            "                compressed_cache,\n"
            "                page_table,\n"
            "                compressed_lengths,\n"
            "                max_model_len,\n"
            "                logical_positions,\n"
            "                indexer_metadata.get_seqlens_int32(),\n"
            "            )\n"
        ),
        new=(
            "            # XTS_QSA_INDEXER_PASS_SCALE_CACHE\n"
            "            _xts_sc_cache = None\n"
            "            if compressed_cache.dtype == torch.uint8:\n"
            "                _xts_pool = indexer_metadata.token_to_kv_pool\n"
            "                _xts_sc_buf = _xts_pool.get_qsa_compressed_k_scale_buffer(self.layer_id)\n"
            "                if _xts_sc_buf is not None:\n"
            "                    _xts_sc_cache = _xts_sc_buf.reshape(\n"
            "                        -1,\n"
            "                        _xts_pool.qsa_compressed_page_size,\n"
            "                        _xts_pool.qsa_index_kv_heads,\n"
            "                        _xts_sc_buf.shape[-1],\n"
            "                    )\n"
            "            return self.select_decode_tokens(\n"
            "                q,\n"
            "                compressed_cache,\n"
            "                page_table,\n"
            "                compressed_lengths,\n"
            "                max_model_len,\n"
            "                logical_positions,\n"
            "                indexer_metadata.get_seqlens_int32(),\n"
            "                compressed_scale_cache=_xts_sc_cache,\n"
            "            )\n"
        ),
    ),
    PatchEntry(
        name="qsa_metadata_prefill_fp8_dequant",
        rel_path="srt/layers/attention/qsa/metadata.py",
        marker="XTS_QSA_META_PREFILL_FP8_DEQUANT",
        old=(
            "            parts.append(compressed_buffer.index_select(0, compressed_locs))\n"
            "        compressed_keys = (\n"
            "            torch.cat(parts, dim=0)\n"
            "            if parts\n"
            "            else compressed_buffer.new_empty(\n"
            "                (0, pool.qsa_index_kv_heads, pool.qsa_index_head_dim)\n"
            "            )\n"
            "        )\n"
        ),
        new=(
            "            # XTS_QSA_META_PREFILL_FP8_DEQUANT\n"
            "            if compressed_buffer.dtype == torch.uint8:\n"
            "                from sglang.kernels.ops.attention.tiered_sparse_kv import qsa_indexer_dequant_fp8\n"
            "                _xts_sc_buf = pool.get_qsa_compressed_k_scale_buffer(layer_id)\n"
            "                parts.append(\n"
            "                    qsa_indexer_dequant_fp8(\n"
            "                        compressed_buffer, _xts_sc_buf, compressed_locs, torch.bfloat16\n"
            "                    )\n"
            "                )\n"
            "            else:\n"
            "                parts.append(compressed_buffer.index_select(0, compressed_locs))\n"
            "        _xts_out_dtype = torch.bfloat16 if compressed_buffer.dtype == torch.uint8 else compressed_buffer.dtype\n"
            "        compressed_keys = (\n"
            "            torch.cat(parts, dim=0)\n"
            "            if parts\n"
            "            else compressed_buffer.new_empty(\n"
            "                (0, pool.qsa_index_kv_heads, pool.qsa_index_head_dim),\n"
            "                dtype=_xts_out_dtype,\n"
            "            )\n"
            "        )\n"
        ),
    ),
    PatchEntry(
        name="qsa_backend_tiered_decode",
        rel_path="srt/layers/attention/qwen_sparse_attn_backend.py",
        marker="XTS_TIERED_KV_QSA_DECODE",
        old=(
            "            return sm80_qsa_paged_sparse_decode(\n"
            "                q,\n"
            "                k_buffer,\n"
            "                v_buffer,\n"
            "                self.req_to_token_pool.req_to_token,\n"
            "                req_indices,\n"
            "                topk_indices,\n"
            "                metadata.sequence_lengths,\n"
            "                layer.scaling,\n"
            "            )\n"
        ),
        new=(
            "            # XTS_TIERED_KV_QSA_DECODE: 4-tok block CLOCK + UVA swap-in + direct slots.\n"
            "            _t_mgr = getattr(self.token_to_kv_pool, \"_xts_tiered_qsa_mgr\", None)\n"
            "            if _t_mgr is not None:\n"
            "                _t_lid = self.token_to_kv_pool._transfer_full_attention_id(layer.layer_id)\n"
            "                _hot_k, _hot_v, _hot_slots = _t_mgr.resolve_and_swap_decode(\n"
            "                    _t_lid,\n"
            "                    self.req_to_token_pool.req_to_token,\n"
            "                    req_indices,\n"
            "                    topk_indices,\n"
            "                    metadata.sequence_lengths,\n"
            "                )\n"
            "                return sm80_qsa_paged_sparse_decode(\n"
            "                    q,\n"
            "                    _hot_k,\n"
            "                    _hot_v,\n"
            "                    self.req_to_token_pool.req_to_token,\n"
            "                    req_indices,\n"
            "                    _hot_slots,\n"
            "                    metadata.sequence_lengths,\n"
            "                    layer.scaling,\n"
            "                    direct_slots=True,\n"
            "                )\n"
            "            return sm80_qsa_paged_sparse_decode(\n"
            "                q,\n"
            "                k_buffer,\n"
            "                v_buffer,\n"
            "                self.req_to_token_pool.req_to_token,\n"
            "                req_indices,\n"
            "                topk_indices,\n"
            "                metadata.sequence_lengths,\n"
            "                layer.scaling,\n"
            "            )\n"
        ),
    ),
    PatchEntry(
        name="qsa_backend_tiered_prefill_dedup",
        rel_path="srt/layers/attention/qwen_sparse_attn_backend.py",
        marker="XTS_TIERED_KV_QSA_PREFILL_DEDUP",
        old=(
            "        req_to_token = self.req_to_token_pool.req_to_token\n"
            "        req_indices = forward_batch.req_pool_indices.tolist()\n"
            "        k_parts = [\n"
        ),
        new=(
            "        req_to_token = self.req_to_token_pool.req_to_token\n"
            "        req_indices = forward_batch.req_pool_indices.tolist()\n"
            "        # XTS_TIERED_KV_QSA_PREFILL_DEDUP: replace full-seq gather with topk-dedup sub-chunks.\n"
            "        _t_mgr = getattr(pool, \"_xts_tiered_qsa_mgr\", None)\n"
            "        if _t_mgr is not None:\n"
            "            from sglang.kernels.ops.attention.tiered_sparse_kv import (\n"
            "                get_qsa_prefill_max_unique_tokens,\n"
            "            )\n"
            "            _t_lid = pool._transfer_full_attention_id(layer.layer_id)\n"
            "            _cu_q_list = cu_seqlens_q.tolist()\n"
            "            _max_uniq = get_qsa_prefill_max_unique_tokens(32768)\n"
            "            _topk_w = max(1, int(topk_indices.shape[1]))\n"
            "            _sub_q_step = max(1, _max_uniq // _topk_w)\n"
            "            _out_parts = []\n"
            "            for _i, _sl_len in enumerate(sequence_lens):\n"
            "                _qs, _qe = int(_cu_q_list[_i]), int(_cu_q_list[_i + 1])\n"
            "                for _s0 in range(_qs, _qe, _sub_q_step):\n"
            "                    _s1 = min(_qe, _s0 + _sub_q_step)\n"
            "                    _k_pk, _v_pk, _rebased = _t_mgr.gather_dedup_kv_for_prefill(\n"
            "                        _t_lid, req_to_token, int(req_indices[_i]), int(_sl_len),\n"
            "                        topk_indices[_s0:_s1], q.dtype, pool.dtype,\n"
            "                    )\n"
            "                    _n_pk = int(_k_pk.shape[0])\n"
            "                    if _n_pk == 0:\n"
            "                        _out_parts.append(q[_s0:_s1].new_zeros((_s1 - _s0, q.shape[1], q.shape[2])))\n"
            "                    else:\n"
            "                        _sub_cu_q = torch.tensor([0, _s1 - _s0], dtype=torch.int32, device=q.device)\n"
            "                        _sub_sl = torch.tensor([_n_pk], dtype=torch.int32, device=q.device)\n"
            "                        _sub_cu_k = torch.tensor([0, _n_pk], dtype=torch.int32, device=q.device)\n"
            "                        _out_parts.append(\n"
            "                            sparse_gqa_fwd_interface_triton_ck(\n"
            "                                q[_s0:_s1].contiguous(), _k_pk, _v_pk, _rebased,\n"
            "                                _sub_cu_q, _sub_cu_k, _sub_sl, layer.scaling,\n"
            "                            )\n"
            "                        )\n"
            "            _out_cat = torch.cat(_out_parts, dim=0) if _out_parts else q.new_empty((0, q.shape[1], q.shape[2]))\n"
            "            return self._pad_extend_output(_out_cat, num_output_rows)\n"
            "        k_parts = [\n"
        ),
    ),
    PatchEntry(
        name="allocator_paged_tiered_invalidate",
        rel_path="srt/mem_cache/allocator/paged.py",
        marker="XTS_TIERED_KV_PAGED_INVALIDATE",
        old=(
            "        if self.free_group is None:\n"
            "            self._release_page_ids(torch.unique(free_index // self.page_size))\n"
        ),
        new=(
            "        if self.free_group is None:\n"
            "            # XTS_TIERED_KV_PAGED_INVALIDATE\n"
            "            _xts_inv = getattr(self, \"_xts_tiered_invalidate_fn\", None)\n"
            "            if _xts_inv is not None:\n"
            "                _xts_inv(free_index)\n"
            "            self._release_page_ids(torch.unique(free_index // self.page_size))\n"
        ),
    ),
    PatchEntry(
        name="allocator_unified_swa_tiered_invalidate",
        rel_path="srt/mem_cache/allocator/unified_hybrid_swa.py",
        marker="XTS_TIERED_KV_USWA_INVALIDATE",
        old=(
            "            v = free_index.detach().to(torch.int64)\n"
            "            v_pages = v // self.page_size\n"
        ),
        new=(
            "            # XTS_TIERED_KV_USWA_INVALIDATE\n"
            "            _xts_inv = getattr(self, \"_xts_tiered_invalidate_fn\", None)\n"
            "            if _xts_inv is not None:\n"
            "                _xts_inv(free_index)\n"
            "            v = free_index.detach().to(torch.int64)\n"
            "            v_pages = v // self.page_size\n"
        ),
    ),
    PatchEntry(
        name="kv_cache_configurator_bind_tiered_invalidate",
        rel_path="srt/mem_cache/kv_cache_configurator.py",
        marker="XTS_TIERED_KV_ALLOCATOR_BIND",
        old=(
            "                    token_to_kv_pool.register_mapping(\n"
            "                        swa_allocator.full_to_swa_index_mapping\n"
            "                    )\n"
            "        return token_to_kv_pool_allocator\n"
        ),
        new=(
            "                    token_to_kv_pool.register_mapping(\n"
            "                        swa_allocator.full_to_swa_index_mapping\n"
            "                    )\n"
            "        # XTS_TIERED_KV_ALLOCATOR_BIND\n"
            "        _xts_t_dsv4 = getattr(token_to_kv_pool, \"_xts_tiered_dsv4_mgr\", None)\n"
            "        _xts_t_qsa = getattr(token_to_kv_pool, \"_xts_tiered_qsa_mgr\", None)\n"
            "        if _xts_t_dsv4 is not None:\n"
            "            token_to_kv_pool_allocator._xts_tiered_invalidate_fn = _xts_t_dsv4.invalidate_full_logical_slots\n"
            "        elif _xts_t_qsa is not None:\n"
            "            token_to_kv_pool_allocator._xts_tiered_invalidate_fn = _xts_t_qsa.invalidate_logical_tokens\n"
            "        return token_to_kv_pool_allocator\n"
        ),
    ),
]


def apply_or_check(sgl_root: pathlib.Path, check_only: bool) -> int:
    ok = True
    for p in PATCHES:
        fpath = sgl_root / p.rel_path
        if not fpath.is_file():
            print(f"[FAIL] {p.name}: missing file {fpath}")
            ok = False
            continue
        text = fpath.read_text(encoding="utf-8")
        if p.marker in text:
            print(f"[skip] {p.name}")
            continue
        if check_only:
            print(f"[pend] {p.name} ({p.rel_path})")
            ok = False
            continue
        cnt = text.count(p.old)
        if cnt != 1:
            print(f"[FAIL] {p.name}: expected 1 occurrence of anchor in {fpath}, found {cnt}")
            ok = False
            continue
        bak = fpath.with_name(fpath.name + ".bak_a100")
        if not bak.exists():
            shutil.copy2(fpath, bak)
        fpath.write_text(text.replace(p.old, p.new, 1), encoding="utf-8")
        print(f"[ ok ] {p.name}")
    ok = ok and _run_common_patchers(sgl_root, check_only)
    return 0 if ok else 1


def _resolve_common_patcher(fname: str) -> pathlib.Path:
    here = pathlib.Path(__file__).resolve()
    candidates = (
        here.parents[2] / "common" / "patches" / fname,
        here.parents[1] / "tools" / fname,
    )
    for c in candidates:
        if c.is_file():
            return c
    return candidates[0]


def _run_common_patchers(sgl_root: pathlib.Path, check_only: bool) -> bool:
    common_specs = (
        ("xts_patch_dsv41_1214", _resolve_common_patcher("patch_dsv41_encoding_1214.py"), "allow_missing_dsv41"),
        ("xts_patch_qwen4_serving_chat", _resolve_common_patcher("patch_qwen4_serving_chat.py"), "allow_missing_target"),
        ("xts_patch_dsv41_output_edit", _resolve_common_patcher("patch_dsv41_output_edit.py"), "allow_missing_target"),
        ("xts_patch_drop_cache_default", _resolve_common_patcher("patch_drop_cache_default.py"), "allow_missing_target"),
    )
    all_ok = True
    for mod_name, patcher, allow_kw in common_specs:
        spec = importlib.util.spec_from_file_location(mod_name, patcher)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load common patcher: {patcher}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        if mod.apply_or_check(sgl_root, check_only=check_only, **{allow_kw: True}) != 0:
            all_ok = False
    return all_ok


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sglang-root",
        required=True,
        help="Path to sglang/python/sglang",
    )
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    return apply_or_check(pathlib.Path(args.sglang_root).expanduser(), args.check)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
