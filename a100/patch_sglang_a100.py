#!/usr/bin/env python3
"""Idempotent anchored patcher for SGLang (98fce73d5) on A100 SM80.

Usage:
  python3 patch_sglang_a100.py --sglang-root /path/to/sglang/python/sglang --check
  python3 patch_sglang_a100.py --sglang-root /path/to/sglang/python/sglang
"""
from __future__ import annotations

import argparse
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
    return 0 if ok else 1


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
