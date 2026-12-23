#!/usr/bin/env python3
"""Idempotent patcher applying Qwen4Moe compat + Thor SM110 optimizations to sglang-qsa.

Usage:
  python3 cuda/thor/patch_thor_sm110.py --sglang-root /path/to/sglang/python/sglang --check
  python3 cuda/thor/patch_thor_sm110.py --sglang-root /path/to/sglang/python/sglang --apply
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent


class PatchStats:
    def __init__(self) -> None:
        self.applied = 0
        self.skipped = 0
        self.todo = 0
        self.failed = 0


def edit_file(
    sglang_root: Path,
    rel: str,
    old: str,
    new: str,
    label: str,
    *,
    check_only: bool,
    stats: PatchStats,
    marker: str | None = None,
) -> None:
    path = sglang_root / rel
    if not path.is_file():
        print(f"[fail] {label}: missing {path}")
        stats.failed += 1
        return
    text = path.read_text(encoding="utf-8")
    already = (marker in text) if marker is not None else (new in text)
    if already:
        print(f"[skip] {label} ({rel})")
        stats.skipped += 1
        return
    cnt = text.count(old)
    if cnt != 1:
        print(f"[fail] {label} ({rel}): expected 1 anchor match, found {cnt}")
        stats.failed += 1
        return
    if check_only:
        print(f"[todo] {label} ({rel})")
        stats.todo += 1
        return
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[apply] {label} ({rel})")
    stats.applied += 1


def copy_file(
    src: Path,
    dst: Path,
    label: str,
    *,
    check_only: bool,
    stats: PatchStats,
) -> None:
    if not src.is_file():
        print(f"[fail] {label}: missing source {src}")
        stats.failed += 1
        return
    if dst.is_file() and src.read_bytes() == dst.read_bytes():
        print(f"[skip] {label} ({dst})")
        stats.skipped += 1
        return
    if check_only:
        print(f"[todo] {label} ({dst})")
        stats.todo += 1
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"[apply] {label} ({dst})")
    stats.applied += 1


def get_compat_edits() -> List[Tuple[str, str, str, str]]:
    """Compat patches from Qwen4Exp -> Qwen4Moe + flashinfer 0.6.17 + transformers 5.15."""
    qwen4_cfg_add = '''        super().__init__(**kwargs, tie_word_embeddings=tie_word_embeddings)


class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
    model_type = "qwen4_moe_vision"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
    model_type = "qwen4_moe_text"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"
    sub_configs = {
        "vision_config": Qwen4MoeVisionConfig,
        "text_config": Qwen4MoeTextConfig,
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


try:
    from transformers import AutoConfig as _AutoConfig

    _AutoConfig.register("qwen4_moe", Qwen4MoeConfig, exist_ok=True)
    _AutoConfig.register("qwen4_moe_text", Qwen4MoeTextConfig, exist_ok=True)
    _AutoConfig.register("qwen4_moe_vision", Qwen4MoeVisionConfig, exist_ok=True)
except Exception:
    pass'''.rstrip("\n")

    return [
        (
            "compat.qwen4_cfg_register",
            "srt/configs/qwen4_exp.py",
            "        super().__init__(**kwargs, tie_word_embeddings=tie_word_embeddings)",
            qwen4_cfg_add,
        ),
        (
            "compat.all_configs_import",
            "srt/configs/all_configs.py",
            "from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig",
            """from sglang.srt.configs.qwen4_exp import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
    Qwen4MoeConfig,
    Qwen4MoeTextConfig,
    Qwen4MoeVisionConfig,
)""",
        ),
        (
            "compat.all_configs_all",
            "srt/configs/all_configs.py",
            '    "Qwen4ExpConfig",\n    "Qwen4ExpTextConfig",',
            '    "Qwen4ExpConfig",\n    "Qwen4ExpTextConfig",\n    "Qwen4ExpVisionConfig",\n    "Qwen4MoeConfig",\n    "Qwen4MoeTextConfig",\n    "Qwen4MoeVisionConfig",',
        ),
        (
            "compat.hf_transformers_import",
            "srt/hf_transformers/common.py",
            "    Qwen4ExpConfig,\n    Qwen4ExpTextConfig,",
            "    Qwen4ExpConfig,\n    Qwen4ExpTextConfig,\n    Qwen4MoeConfig,\n    Qwen4MoeTextConfig,",
        ),
        (
            "compat.hf_transformers_list",
            "srt/hf_transformers/common.py",
            "        Qwen4ExpConfig,\n        Qwen4ExpTextConfig,",
            "        Qwen4ExpConfig,\n        Qwen4ExpTextConfig,\n        Qwen4MoeConfig,\n        Qwen4MoeTextConfig,",
        ),
        (
            "compat.model_config_is_qwen4",
            "srt/configs/model_config.py",
            '''def is_qwen4_exp(config) -> bool:
    return _hf_arch(config) in (
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLMMTP",
    )''',
            '''def is_qwen4_exp(config) -> bool:
    return _hf_arch(config) in (
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLMMTP",
        "Qwen4MoeForConditionalGeneration",
        "Qwen4MoeForCausalLMMTP",
    )''',
        ),
        (
            "compat.model_config_draft",
            "srt/configs/model_config.py",
            '        if (\n            is_draft_model\n            and self.hf_config.architectures[0] == "Qwen4ExpForConditionalGeneration"\n        ):',
            '''        if is_draft_model and self.hf_config.architectures[0] in (
            "Qwen4ExpForConditionalGeneration",
            "Qwen4MoeForConditionalGeneration",
        ):''',
        ),
        (
            "compat.model_config_mixed",
            "srt/configs/model_config.py",
            '''            has_modelopt_mixed_layers = any(
                str(layer_info.get("quant_algo", "")).upper()
                in ("NVFP4", "W4A16_NVFP4", "W4A8_MXFP4_FP8")
                for layer_info in quantized_layers.values()
                if isinstance(layer_info, dict)
            )
            if has_modelopt_mixed_layers:
                return {"quant_method": "modelopt_mixed", "quant_algo": quant_algo}''',
            '''            has_modelopt_mixed_layers = any(
                str(layer_info.get("quant_algo", "")).upper()
                in ("NVFP4", "W4A16_NVFP4", "W4A8_MXFP4_FP8")
                for layer_info in quantized_layers.values()
                if isinstance(layer_info, dict)
            )
            config_groups = json_quant_configs.get("config_groups") or {}
            has_group_nvfp4 = any(
                isinstance(grp, dict)
                and isinstance(grp.get("weights"), dict)
                and str(grp["weights"].get("type", "")).lower() == "float"
                and grp["weights"].get("num_bits") == 4
                for grp in config_groups.values()
            )
            if has_modelopt_mixed_layers or has_group_nvfp4:
                return {"quant_method": "modelopt_mixed", "quant_algo": quant_algo}''',
        ),
        (
            "compat.model_config_list1",
            "srt/configs/model_config.py",
            '    "Qwen4ExpForConditionalGeneration",\n    "InternS2PreviewForConditionalGeneration",',
            '    "Qwen4ExpForConditionalGeneration",\n    "Qwen4MoeForConditionalGeneration",\n    "InternS2PreviewForConditionalGeneration",',
        ),
        (
            "compat.model_config_list2",
            "srt/configs/model_config.py",
            '    "Qwen4ExpForConditionalGeneration",\n    "MuseGlimmerForConditionalGeneration",',
            '    "Qwen4ExpForConditionalGeneration",\n    "Qwen4MoeForConditionalGeneration",\n    "MuseGlimmerForConditionalGeneration",',
        ),
        (
            "compat.modelopt_config_groups",
            "srt/layers/quantization/modelopt_quant.py",
            '''        if quant_algo != "MIXED_PRECISION":
            raise ValueError(
                "ModelOptMixedPrecisionConfig only supports MIXED_PRECISION checkpoints."
            )
        if not quantized_layers:
            raise ValueError(
                "MIXED_PRECISION quantization requires a non-empty quantized_layers map."
            )''',
            '''        if quant_algo != "MIXED_PRECISION":
            raise ValueError(
                "ModelOptMixedPrecisionConfig only supports MIXED_PRECISION checkpoints."
            )
        if not quantized_layers and isinstance(config.get("config_groups"), dict):
            synthesized: Dict[str, Dict[str, Any]] = {}
            for grp in config["config_groups"].values():
                if not isinstance(grp, dict):
                    continue
                w_cfg = grp.get("weights") if isinstance(grp.get("weights"), dict) else grp
                w_type = str(w_cfg.get("type", "")).lower()
                n_bits = w_cfg.get("num_bits")
                if w_type == "float" and n_bits == 4:
                    entry: Dict[str, Any] = {
                        "quant_algo": "NVFP4",
                        "group_size": int(w_cfg.get("group_size", 16)),
                    }
                elif w_type == "float" and n_bits == 8:
                    entry = {"quant_algo": "FP8"}
                    if w_cfg.get("group_size") is not None:
                        entry["group_size"] = int(w_cfg["group_size"])
                else:
                    continue
                for tgt in grp.get("targets") or []:
                    if isinstance(tgt, str) and tgt:
                        synthesized[tgt] = dict(entry)
            if synthesized:
                quantized_layers = synthesized
        if not quantized_layers:
            raise ValueError(
                "MIXED_PRECISION quantization requires a non-empty quantized_layers map."
            )''',
        ),
        (
            "compat.qwen3_5_text_types",
            "srt/models/qwen3_5.py",
            '_QWEN3_5_MOE_TEXT_MODEL_TYPES = ("qwen3_5_moe_text", "qwen4_exp_text")',
            '_QWEN3_5_MOE_TEXT_MODEL_TYPES = ("qwen3_5_moe_text", "qwen4_exp_text", "qwen4_moe_text")',
        ),
        (
            "compat.qwen4_exp_entry",
            "srt/models/qwen4_exp.py",
            "EntryClass = [Qwen4ExpForConditionalGeneration]",
            '''class Qwen4MoeForConditionalGeneration(Qwen4ExpForConditionalGeneration):
    """Alias for Qwen4-MoE checkpoints declaring architectures=["Qwen4MoeForConditionalGeneration"]."""


EntryClass = [Qwen4ExpForConditionalGeneration, Qwen4MoeForConditionalGeneration]''',
        ),
        (
            "compat.qwen4_exp_mtp_entry",
            "srt/models/qwen4_exp_mtp.py",
            "EntryClass = [Qwen4ExpForCausalLMMTP]",
            '''class Qwen4MoeForCausalLMMTP(Qwen4ExpForCausalLMMTP):
    pass


EntryClass = [Qwen4ExpForCausalLMMTP, Qwen4MoeForCausalLMMTP]''',
        ),
        (
            "compat.model_overrides_qwen4",
            "srt/arg_groups/model_overrides/qwen4_exp.py",
            '@_register_for("Qwen4ExpForConditionalGeneration")',
            '@_register_for("Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration")',
        ),
        (
            "compat.overrides_minicpm",
            "srt/arg_groups/overrides.py",
            '        "Qwen4ExpForConditionalGeneration",\n        "MiniCPMV4_6ForConditionalGeneration",',
            '        "Qwen4ExpForConditionalGeneration",\n        "Qwen4MoeForConditionalGeneration",\n        "MiniCPMV4_6ForConditionalGeneration",',
        ),
        (
            "compat.overrides_interns2",
            "srt/arg_groups/overrides.py",
            '        "Qwen4ExpForConditionalGeneration",\n        "InternS2PreviewForConditionalGeneration",',
            '        "Qwen4ExpForConditionalGeneration",\n        "Qwen4MoeForConditionalGeneration",\n        "InternS2PreviewForConditionalGeneration",',
        ),
        (
            "compat.overrides_kimi",
            "srt/arg_groups/overrides.py",
            '        "Qwen4ExpForConditionalGeneration",\n        "KimiK25ForConditionalGeneration",',
            '        "Qwen4ExpForConditionalGeneration",\n        "Qwen4MoeForConditionalGeneration",\n        "KimiK25ForConditionalGeneration",',
        ),
        (
            "compat.overrides_mixed_quant",
            "srt/arg_groups/overrides.py",
            '        and view.quantization == "modelopt_fp4"',
            '        and view.quantization in ("modelopt_fp4", "modelopt_mixed")',
        ),
        (
            "compat.load_model_utils_arch",
            "srt/model_executor/model_runner_components/load_model_utils.py",
            'is_qwen4_exp = "Qwen4ExpForConditionalGeneration" in architectures',
            'is_qwen4_exp = any(\n            a in architectures\n            for a in ("Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration")\n        )',
        ),
        (
            "compat.update_config_vision",
            "srt/configs/update_config.py",
            '        [model_config.hf_config, "vision_config", "qwen4_exp", "num_heads"],',
            '        [model_config.hf_config, "vision_config", "qwen4_exp", "num_heads"],\n        [model_config.hf_config, "vision_config", "qwen4_moe", "num_heads"],',
        ),
        (
            "compat.mrope_type",
            "srt/layers/rotary_embedding/mrope_rope_index.py",
            '        or model_type == "qwen4_exp"',
            '        or model_type in ("qwen4_exp", "qwen4_moe")',
        ),
        (
            "compat.mrope_list",
            "srt/layers/rotary_embedding/mrope_rope_index.py",
            '                    "qwen4_exp",\n                    "intern_s2_preview",',
            '                    "qwen4_exp",\n                    "qwen4_moe",\n                    "intern_s2_preview",',
        ),
        (
            "compat.qwen_vl_import",
            "srt/multimodal/processors/qwen_vl.py",
            "from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration",
            """from sglang.srt.models.qwen4_exp import (
    Qwen4ExpForConditionalGeneration,
    Qwen4MoeForConditionalGeneration,
)""",
        ),
        (
            "compat.qwen_vl_models",
            "srt/multimodal/processors/qwen_vl.py",
            "        Qwen4ExpForConditionalGeneration,\n    ]",
            "        Qwen4ExpForConditionalGeneration,\n        Qwen4MoeForConditionalGeneration,\n    ]",
        ),
        (
            "compat.qwen_vl_mt1",
            "srt/multimodal/processors/qwen_vl.py",
            '            "qwen4_exp",\n            "intern_s2_preview",\n            "interns2_mobius",\n        ):',
            '            "qwen4_exp",\n            "qwen4_moe",\n            "intern_s2_preview",\n            "interns2_mobius",\n        ):',
        ),
        (
            "compat.qwen_vl_mt2",
            "srt/multimodal/processors/qwen_vl.py",
            '        if self.model_type not in (\n            "qwen3_vl",\n            "qwen3_vl_moe",\n            "qwen3_5",\n            "qwen3_5_moe",\n            "qwen4_exp",',
            '        if self.model_type not in (\n            "qwen3_vl",\n            "qwen3_vl_moe",\n            "qwen3_5",\n            "qwen3_5_moe",\n            "qwen4_exp",\n            "qwen4_moe",',
        ),
        (
            "compat.qwen_vl_mt3",
            "srt/multimodal/processors/qwen_vl.py",
            '                "qwen4_exp",\n                "intern_s2_preview",',
            '                "qwen4_exp",\n                "qwen4_moe",\n                "intern_s2_preview",',
        ),
        (
            "compat.qwen_vl_mt4",
            "srt/multimodal/processors/qwen_vl.py",
            '        if self.hf_config.model_type in (\n            "qwen3_vl",\n            "qwen3_vl_moe",\n            "qwen3_5",\n            "qwen3_5_moe",\n            "qwen4_exp",',
            '        if self.hf_config.model_type in (\n            "qwen3_vl",\n            "qwen3_vl_moe",\n            "qwen3_5",\n            "qwen3_5_moe",\n            "qwen4_exp",\n            "qwen4_moe",',
        ),
        (
            "compat.boundary_reduction",
            "srt/arg_groups/boundary_reduction.py",
            '    "Qwen4ExpForConditionalGeneration",\n    "Qwen4ExpForCausalLMMTP",',
            '    "Qwen4ExpForConditionalGeneration",\n    "Qwen4ExpForCausalLMMTP",\n    "Qwen4MoeForConditionalGeneration",\n    "Qwen4MoeForCausalLMMTP",',
        ),
        (
            "compat.cp_tp_list",
            "srt/arg_groups/cp_tp_group_sharing_hook.py",
            '    "Qwen4ExpForConditionalGeneration",\n    "KimiK31ForConditionalGeneration",',
            '    "Qwen4ExpForConditionalGeneration",\n    "Qwen4MoeForConditionalGeneration",\n    "KimiK31ForConditionalGeneration",',
        ),
        (
            "compat.cp_tp_arch1",
            "srt/arg_groups/cp_tp_group_sharing_hook.py",
            '    if arch == "Qwen4ExpForConditionalGeneration":',
            '    if arch in ("Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"):',
        ),
        (
            "compat.cp_tp_arch2",
            "srt/arg_groups/cp_tp_group_sharing_hook.py",
            '    if model.hf_config.architectures[0] == "Qwen4ExpForConditionalGeneration":',
            '    if model.hf_config.architectures[0] in ("Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"):',
        ),
        (
            "compat.layernorm_sp_hook",
            "srt/arg_groups/layernorm_sp_hook.py",
            '    if architecture and architecture.startswith("Qwen4Exp"):',
            '    if architecture and (architecture.startswith("Qwen4Exp") or architecture.startswith("Qwen4Moe")):',
        ),
        (
            "compat.model_hook",
            "srt/arg_groups/model_hook.py",
            '        "Qwen4ExpForConditionalGeneration",\n    ]:',
            '        "Qwen4ExpForConditionalGeneration",\n        "Qwen4MoeForConditionalGeneration",\n    ]:',
        ),
        (
            "compat.qwen3_moe_override",
            "srt/arg_groups/model_overrides/qwen3_moe.py",
            '    "Qwen4ExpForConditionalGeneration",\n)',
            '    "Qwen4ExpForConditionalGeneration",\n    "Qwen4MoeForConditionalGeneration",\n)',
        ),
        (
            "compat.pd_disagg",
            "srt/arg_groups/pd_disaggregation_hook.py",
            '        "Qwen4ExpForConditionalGeneration",\n        "InternS2PreviewForConditionalGeneration",',
            '        "Qwen4ExpForConditionalGeneration",\n        "Qwen4MoeForConditionalGeneration",\n        "InternS2PreviewForConditionalGeneration",',
        ),
        (
            "compat.spec_hook",
            "srt/arg_groups/speculative_hook.py",
            '        "Qwen4ExpForConditionalGeneration",\n    ]:',
            '        "Qwen4ExpForConditionalGeneration",\n        "Qwen4MoeForConditionalGeneration",\n    ]:',
        ),
        (
            "compat.layernorm_sp",
            "srt/layers/layernorm_sp.py",
            '        "Qwen4ExpForCausalLM",\n        "Qwen4ExpForConditionalGeneration",',
            '        "Qwen4ExpForCausalLM",\n        "Qwen4ExpForConditionalGeneration",\n        "Qwen4MoeForCausalLM",\n        "Qwen4MoeForConditionalGeneration",',
        ),
        (
            "compat.flashinfer_autotune_import",
            "srt/model_executor/runner/flashinfer_autotune.py",
            "    from flashinfer import autotune_v2",
            "    try:\n        from flashinfer import autotune_v2\n    except ImportError:\n        autotune_v2 = None",
        ),
        (
            "compat.flashinfer_autotune_ctx",
            "srt/model_executor/runner/flashinfer_autotune.py",
            '            autotune_v2(mode="tune", persistent_cache=False),',
            '            (\n                autotune_v2(mode="tune", persistent_cache=False)\n                if autotune_v2 is not None\n                else empty_context()\n            ),',
        ),
        (
            "compat.speculative_sampling_fi0617_helper",
            "kernels/jit/include/sgl_kernel/speculative/sampling.cuh",
            "using namespace flashinfer::sampling;\nusing namespace cub;\n\ntemplate <",
            """using namespace flashinfer::sampling;
using namespace cub;

template <
    uint32_t VEC_SIZE,
    uint32_t BLOCK_THREADS,
    BlockScanAlgorithm SCAN_ALGORITHM,
    BlockReduceAlgorithm REDUCE_ALGORITHM,
    bool DETERMINISTIC,
    typename Predicate,
    typename DType>
__device__ __forceinline__ auto DeviceSamplingFromProbCompat(
    int,
    uint32_t i,
    uint32_t d,
    Predicate pred,
    DType u,
    vec_t<DType, VEC_SIZE> prob_vec,
    DType& aggregate,
    int& last_valid_index,
    SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>* temp_storage)
    -> decltype(DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
        i, d, pred, u, prob_vec, aggregate, last_valid_index, temp_storage)) {
  DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
      i, d, pred, u, prob_vec, aggregate, last_valid_index, temp_storage);
}

template <
    uint32_t VEC_SIZE,
    uint32_t BLOCK_THREADS,
    BlockScanAlgorithm SCAN_ALGORITHM,
    BlockReduceAlgorithm REDUCE_ALGORITHM,
    bool DETERMINISTIC,
    typename Predicate,
    typename DType>
__device__ __forceinline__ void DeviceSamplingFromProbCompat(
    long,
    uint32_t i,
    uint32_t d,
    Predicate pred,
    DType u,
    vec_t<DType, VEC_SIZE> prob_vec,
    DType& aggregate,
    int& last_valid_index,
    SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>* temp_storage) {
  (void)last_valid_index;
  DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
      i, d, pred, u, prob_vec, aggregate, temp_storage);
}

template <""",
        ),
        (
            "compat.speculative_sampling_fi0617_call",
            "kernels/jit/include/sgl_kernel/speculative/sampling.cuh",
            """    DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
        i,
        d,
        [&](DType x) { return x > 0; },
        u,
        relu_q_minus_p_vec,
        aggregate_relu_q_minus_p,
        last_valid_index,
        &temp_storage);""",
            """    DeviceSamplingFromProbCompat<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
        0,
        i,
        d,
        [&](DType x) { return x > 0; },
        u,
        relu_q_minus_p_vec,
        aggregate_relu_q_minus_p,
        last_valid_index,
        &temp_storage);""",
        ),
        (
            "compat.template_manager_qwen4_openai_format",
            "srt/parser/template_manager.py",
            """                else:
                    # Default to string content format if no template was found
                    self._jinja_template_content_format = "string"
                    logger.info(
                        "No chat template found, defaulting to 'string' content format"
                    )""",
            """                else:
                    hf_cfg = getattr(tokenizer_manager.model_config, "hf_config", None)
                    mt = getattr(hf_cfg, "model_type", None)
                    tok_cls = (
                        type(tokenizer_manager.tokenizer).__name__
                        if tokenizer_manager.tokenizer
                        else ""
                    )
                    if mt in ("qwen4_exp", "qwen4_moe") or tok_cls == "Qwen4Tokenizer":
                        self._jinja_template_content_format = "openai"
                        logger.info(
                            "Detected Qwen4 Python chat encoder without Jinja template; using 'openai' content format"
                        )
                    else:
                        # Default to string content format if no template was found
                        self._jinja_template_content_format = "string"
                        logger.info(
                            "No chat template found, defaulting to 'string' content format"
                        )""",
        ),
        (
            "compat.mm_schedule_qwen4",
            "srt/managers/mm_schedule.py",
            """        "Qwen3_5MoeForConditionalGeneration",
        "KimiK25ForConditionalGeneration",""",
            """        "Qwen3_5MoeForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
        "KimiK25ForConditionalGeneration",""",
        ),
        (
            "compat.protocol_qwen4_thinking_inputs",
            "srt/entrypoints/openai/protocol.py",
            """    @model_validator(mode="before")
    @classmethod
    def normalize_reasoning_inputs(cls, values: Dict):
        r = values.get("reasoning")
        thinking = None

        if r is not None and isinstance(r, dict):
            effort = r.get("effort")
            if effort is None:
                effort = r.get("reasoning_effort")
            if effort is not None:
                values["reasoning_effort"] = _parse_effort(effort, "reasoning effort")

            enabled = (
                r.get("enabled")
                if r.get("enabled") is not None
                else r.get("enable", False)
            )
            if isinstance(enabled, str):
                enabled = enabled.strip().lower() in {"1", "true", "yes", "y", "on"}
            if enabled:
                thinking = True

        # thinking.effort outranks reasoning.effort and reasoning_effort;
        # chat_template_kwargs still wins, since renderers only fill unset keys.
        thinking_type = None
        thinking_config = values.get("thinking")
        if isinstance(thinking_config, dict):
            thinking_effort = thinking_config.get("effort")
            if thinking_effort is not None:
                values["reasoning_effort"] = _parse_effort(
                    thinking_effort, "thinking effort"
                )
            thinking_type = thinking_config.get("type")

        effort = values.get("reasoning_effort")
        if effort is not None:
            thinking = effort != "none"
        if thinking_type is not None:
            thinking = thinking_type != "disabled"
        elif isinstance(thinking_config, dict) and thinking is None:
            thinking = True

        if thinking is not None:
            ctk = values.get("chat_template_kwargs")
            if not isinstance(ctk, dict):
                ctk = {}
            # different models check different keys:
            # - "thinking" for deepseek-v3, kimi_k2
            # - "enable_thinking" for qwen3, glm45, nemotron_3, interns1
            ctk.setdefault("thinking", thinking)
            ctk.setdefault("enable_thinking", thinking)
            values["chat_template_kwargs"] = ctk

        return values""",
            """    @model_validator(mode="before")
    @classmethod
    def normalize_reasoning_inputs(cls, values: Dict):
        def _coerce_off_effort(val):
            return "none" if isinstance(val, str) and val.strip().lower() == "off" else val

        if "reasoning_effort" in values and values["reasoning_effort"] is not None:
            values["reasoning_effort"] = _coerce_off_effort(values["reasoning_effort"])

        r = values.get("reasoning")
        thinking = None

        if r is not None and isinstance(r, dict):
            effort = r.get("effort")
            if effort is None:
                effort = r.get("reasoning_effort")
            if effort is not None:
                values["reasoning_effort"] = _parse_effort(
                    _coerce_off_effort(effort), "reasoning effort"
                )

            enabled = (
                r.get("enabled")
                if r.get("enabled") is not None
                else r.get("enable", False)
            )
            if isinstance(enabled, str):
                enabled = enabled.strip().lower() in {"1", "true", "yes", "y", "on"}
            if enabled:
                thinking = True

        raw_enable_thinking = values.pop("enable_thinking", None)

        # thinking.effort outranks reasoning.effort and reasoning_effort;
        # chat_template_kwargs still wins, since renderers only fill unset keys.
        thinking_type = None
        thinking_config = values.get("thinking")
        if isinstance(thinking_config, dict):
            thinking_effort = thinking_config.get("effort")
            if thinking_effort is not None:
                values["reasoning_effort"] = _parse_effort(
                    _coerce_off_effort(thinking_effort), "thinking effort"
                )
            thinking_type = thinking_config.get("type")
        elif isinstance(thinking_config, bool):
            thinking = thinking_config

        effort = values.get("reasoning_effort")
        if effort is not None:
            thinking = effort != "none"
        if thinking_type is not None:
            thinking = thinking_type != "disabled"
        elif isinstance(thinking_config, dict) and thinking is None:
            thinking = True

        if isinstance(raw_enable_thinking, bool):
            ctk = values.get("chat_template_kwargs")
            if not isinstance(ctk, dict):
                ctk = {}
            ctk.setdefault("enable_thinking", raw_enable_thinking)
            values["chat_template_kwargs"] = ctk
            if thinking is None:
                thinking = raw_enable_thinking

        if thinking is not None:
            ctk = values.get("chat_template_kwargs")
            if not isinstance(ctk, dict):
                ctk = {}
            # different models check different keys:
            # - "thinking" for deepseek-v3, kimi_k2
            # - "enable_thinking" for qwen3, glm45, nemotron_3, interns1
            ctk.setdefault("thinking", thinking)
            ctk.setdefault("enable_thinking", thinking)
            values["chat_template_kwargs"] = ctk

        return values""",
        ),
        (
            "compat.serving_chat_qwen4_helper",
            "srt/entrypoints/openai/serving_chat.py",
            """    request.reasoning_effort = effort if effort in _M3_REASONING_EFFORTS else None
    request.chat_template_kwargs = template_kwargs


def _extract_video_question(""",
            """    request.reasoning_effort = effort if effort in _M3_REASONING_EFFORTS else None
    request.chat_template_kwargs = template_kwargs


_QWEN4_ALLOWED_TEMPLATE_KWARGS = frozenset({"enable_thinking", "preserve_thinking"})


def _normalize_qwen4_thinking_request(request: ChatCompletionRequest) -> None:
    \"\"\"Normalize OpenAI/Anthropic thinking params onto Qwen4 template kwargs/efforts.\"\"\"
    ctk = dict(request.chat_template_kwargs or {})
    ctk_thinking = ctk.pop("thinking", None)
    effort = request.reasoning_effort
    if effort is None:
        effort = ctk.pop("reasoning_effort", None)
    else:
        ctk.pop("reasoning_effort", None)

    thinking_cfg = request.thinking if request.thinking is not None else ctk_thinking
    if isinstance(thinking_cfg, dict) and effort is None:
        effort = thinking_cfg.get("effort")

    mapped_effort = None
    if isinstance(effort, str):
        e_low = effort.strip().lower()
        if e_low in ("none", "off", "no_think", "disabled"):
            mapped_effort = "off"
        elif e_low in ("minimal", "low"):
            mapped_effort = "low"
        elif e_low in ("medium", "high"):
            mapped_effort = "high"
        elif e_low in ("xhigh", "max", "ultra"):
            mapped_effort = "xhigh"
        else:
            mapped_effort = effort
    elif isinstance(effort, (int, float)) and not isinstance(effort, bool):
        if effort <= 0.0:
            mapped_effort = "off"
        elif effort <= 0.4:
            mapped_effort = "low"
        elif effort <= 0.85:
            mapped_effort = "high"
        else:
            mapped_effort = "xhigh"

    enable_thinking = ctk.get("enable_thinking")
    explicit_disabled = (
        (isinstance(thinking_cfg, dict) and thinking_cfg.get("type") == "disabled")
        or thinking_cfg is False
        or enable_thinking is False
    )
    if explicit_disabled:
        enable_thinking = False
        mapped_effort = "off"
    elif mapped_effort == "off":
        enable_thinking = False
    elif isinstance(thinking_cfg, dict) or isinstance(thinking_cfg, bool):
        if enable_thinking is None:
            enable_thinking = True
    elif mapped_effort is not None and enable_thinking is None:
        enable_thinking = True

    filtered_ctk = {
        k: v for k, v in ctk.items() if k in _QWEN4_ALLOWED_TEMPLATE_KWARGS
    }
    if enable_thinking is not None:
        filtered_ctk["enable_thinking"] = enable_thinking
    request.chat_template_kwargs = filtered_ctk or None
    request.reasoning_effort = mapped_effort


def _extract_video_question(""",
        ),
        (
            "compat.serving_chat_qwen4_init",
            "srt/entrypoints/openai/serving_chat.py",
            """        self.is_minimax_m3 = (
            hasattr(self.tokenizer_manager.model_config, "hf_config")
            and hasattr(self.tokenizer_manager.model_config.hf_config, "model_type")
            and self.tokenizer_manager.model_config.hf_config.model_type
            == "minimax_m3_vl"
        )""",
            """        self.is_minimax_m3 = (
            hasattr(self.tokenizer_manager.model_config, "hf_config")
            and hasattr(self.tokenizer_manager.model_config.hf_config, "model_type")
            and self.tokenizer_manager.model_config.hf_config.model_type
            == "minimax_m3_vl"
        )
        self.is_qwen4 = (
            hasattr(self.tokenizer_manager.model_config, "hf_config")
            and getattr(
                self.tokenizer_manager.model_config.hf_config, "model_type", None
            )
            in ("qwen4_exp", "qwen4_moe")
        ) or (
            type(self.tokenizer_manager.tokenizer).__name__ == "Qwen4Tokenizer"
        )""",
        ),
        (
            "compat.serving_chat_qwen4_call",
            "srt/entrypoints/openai/serving_chat.py",
            """        if self.is_minimax_m3:
            _normalize_minimax_m3_request(request)

        normalize_hunyuan_reasoning_effort(""",
            """        if self.is_minimax_m3:
            _normalize_minimax_m3_request(request)

        if self.is_qwen4:
            _normalize_qwen4_thinking_request(request)

        normalize_hunyuan_reasoning_effort(""",
        ),
        (
            "compat.serving_cache_report_imports",
            "srt/arg_groups/fields/serving.py",
            "from __future__ import annotations\n\nimport json\n",
            "from __future__ import annotations\n\nimport argparse\nimport json\n",
        ),
        (
            "compat.serving_cache_report_default_true",
            "srt/arg_groups/fields/serving.py",
            """    enable_cache_report: A[
        bool,
        "Return number of cached tokens in usage.prompt_tokens_details for each openai request.",
    ] = False""",
            """    enable_cache_report: A[
        bool,
        Arg(
            help="Return number of cached tokens in usage.prompt_tokens_details for each openai request (enabled by default in xiaotu-sglang; pass --no-enable-cache-report to disable).",
            action=argparse.BooleanOptionalAction,
        ),
    ] = True""",
        ),
        (
            "compat.device_sleep_on_idle_imports",
            "srt/arg_groups/fields/device.py",
            """from __future__ import annotations

from typing import (
    Callable,
    List,
    Optional,
)

import msgspec

from sglang.srt.arg_groups.arg_utils import A, Derived""",
            """from __future__ import annotations

import argparse
from typing import (
    Callable,
    List,
    Optional,
)

import msgspec

from sglang.srt.arg_groups.arg_utils import A, Arg, Derived""",
        ),
        (
            "compat.device_sleep_on_idle_default_true",
            "srt/arg_groups/fields/device.py",
            '    sleep_on_idle: A[bool, "Reduce CPU usage when sglang is idle."] = False',
            """    sleep_on_idle: A[
        bool,
        Arg(
            help="Reduce CPU usage when sglang is idle (enabled by default in xiaotu-sglang; pass --no-sleep-on-idle to disable).",
            action=argparse.BooleanOptionalAction,
        ),
    ] = True""",
        ),
    ]


def get_sm110_perf_edits() -> List[Tuple[str, str, str, str]]:
    """SM110 performance optimization edits."""
    return [
        (
            "sm110.nvfp4_draft_head_import",
            "srt/layers/nvfp4_draft_head.py",
            "from sglang.srt.utils.device import is_sm120_supported",
            "from sglang.srt.utils.device import is_sm110_supported, is_sm120_supported",
        ),
        (
            "sm110.nvfp4_draft_head_dequant",
            "srt/layers/nvfp4_draft_head.py",
            '''@torch.no_grad()
def _dequant_rows(source_head: nn.Module, row_start: int, row_end: int) -> torch.Tensor:
    weight = source_head.weight
    if weight.dtype in (torch.bfloat16, torch.float16):
        return weight[row_start:row_end].to(torch.bfloat16)
    block_n, block_k = _block_source_block_size(source_head)''',
            '''@torch.no_grad()
def _dequant_rows(source_head: nn.Module, row_start: int, row_end: int) -> torch.Tensor:
    weight = source_head.weight
    if weight.dtype in (torch.bfloat16, torch.float16):
        return weight[row_start:row_end].to(torch.bfloat16)
    if hasattr(source_head, "weight_channel_scale"):
        w8 = weight[row_start:row_end].float()
        sc = source_head.weight_channel_scale[0, row_start:row_end].unsqueeze(1).float()
        return (w8 * sc).to(torch.bfloat16)
    block_n, block_k = _block_source_block_size(source_head)''',
        ),
        (
            "sm110.nvfp4_draft_head_gate",
            "srt/layers/nvfp4_draft_head.py",
            '''    if is_fp8 and not hasattr(source_head, "weight_block_scale"):
        logger.warning("nvfp4 draft head: fp8 source without block scales")
        return None
    if not is_sm120_supported():
        logger.warning("--enable-nvfp4-draft-lm-head is SM120-only; ignored")
        return None''',
            '''    if is_fp8 and not (
        hasattr(source_head, "weight_block_scale")
        or hasattr(source_head, "weight_channel_scale")
    ):
        logger.warning("nvfp4 draft head: fp8 source without block or channel scales")
        return None
    if not (is_sm120_supported() or is_sm110_supported()):
        logger.warning("--enable-nvfp4-draft-lm-head requires SM110/SM120; ignored")
        return None''',
        ),
        (
            "sm110.fp8_lm_head_import",
            "srt/layers/fp8_lm_head.py",
            "from sglang.srt.utils.device import is_sm120_supported",
            "from sglang.srt.utils.device import is_sm110_supported, is_sm120_supported",
        ),
        (
            "sm110.fp8_lm_head_dispatch",
            "srt/layers/fp8_lm_head.py",
            '''    if getattr(lm_head, "weight_is_e3m4", False):
        logger.warning(
            "lm head is already packed as fp8_e3m4; refusing to re-quantize "
            "it as e4m3 (the e3m4 bytes would be read as e4m3)"
        )
        return False
    ok = _check_block128_head(lm_head, "e4m3")''',
            '''    if getattr(lm_head, "weight_is_e3m4", False):
        logger.warning(
            "lm head is already packed as fp8_e3m4; refusing to re-quantize "
            "it as e4m3 (the e3m4 bytes would be read as e4m3)"
        )
        return False
    if is_sm110_supported():
        from sglang.srt.layers.sm110_fp8_dense import (
            quantize_lm_head_to_fp8_rowwise_sm110,
        )

        return quantize_lm_head_to_fp8_rowwise_sm110(lm_head)
    ok = _check_block128_head(lm_head, "e4m3")''',
        ),
        (
            "sm110.fp8_shared_expert_import",
            "srt/layers/fp8_shared_expert.py",
            "from sglang.srt.utils.device import is_sm120_supported",
            "from sglang.srt.utils.device import is_sm110_supported, is_sm120_supported",
        ),
        (
            "sm110.fp8_shared_expert_dispatch",
            "srt/layers/fp8_shared_expert.py",
            '''    weight = getattr(linear, "weight", None)
    if weight is None or weight.dtype == torch.float8_e4m3fn:
        return False
    if weight.dtype not in (torch.bfloat16, torch.float16):''',
            '''    weight = getattr(linear, "weight", None)
    if weight is None or weight.dtype == torch.float8_e4m3fn:
        return False
    if is_sm110_supported():
        from sglang.srt.layers.sm110_fp8_dense import quantize_linear_to_fp8_rowwise

        return quantize_linear_to_fp8_rowwise(linear)
    if weight.dtype not in (torch.bfloat16, torch.float16):''',
        ),
        (
            "sm110.qwen4_exp_dense_hook",
            "srt/models/qwen4_exp.py",
            '''        for module in self.modules():
            if isinstance(module, Qwen3_5GatedDeltaNet):
                module.finalize_fused_in_proj()''',
            '''        if os.environ.get("SGLANG_SM110_FP8_DENSE", "0") == "1":
            from sglang.srt.layers.sm110_fp8_dense import (
                quantize_qwen4_dense_fp8_sm110,
            )

            n_dense = quantize_qwen4_dense_fp8_sm110(
                self,
                include_shared_expert=not get_exec().features.enable_fp8_shared_expert,
            )
            if n_dense:
                logger.info(
                    "SM110 FP8 dense: quantized %d target projections to rowwise FP8 W8A8",
                    n_dense,
                )

        for module in self.modules():
            if isinstance(module, Qwen3_5GatedDeltaNet):
                module.finalize_fused_in_proj()''',
        ),
        (
            "sm110.qwen4_exp_mtp_dense_hook",
            "srt/models/qwen4_exp_mtp.py",
            '''        features = get_exec().features
        if features.enable_fp8_shared_expert and features.enable_fp8_shared_expert_mtp:''',
            '''        import os

        features = get_exec().features
        if os.environ.get("SGLANG_SM110_FP8_DENSE", "0") == "1":
            from sglang.srt.layers.sm110_fp8_dense import (
                quantize_qwen4_dense_fp8_sm110,
            )

            n_dense = quantize_qwen4_dense_fp8_sm110(
                self.model,
                include_shared_expert=not (
                    features.enable_fp8_shared_expert
                    and features.enable_fp8_shared_expert_mtp
                ),
            )
            if n_dense:
                logger.info(
                    "SM110 FP8 dense: quantized %d draft (MTP) projections to rowwise FP8 W8A8",
                    n_dense,
                )
        if features.enable_fp8_shared_expert and features.enable_fp8_shared_expert_mtp:''',
        ),
        (
            "sm110.gdn_flashinfer_verify_gate",
            "srt/layers/attention/linear/kernels/gdn_flashinfer.py",
            "        self.supports_target_verify = sm_major in (9, 10)",
            "        self.supports_target_verify = sm_major in (9, 10, 11)",
        ),
        (
            "sm110.gdn_flashinfer_decode_i32",
            "srt/layers/attention/linear/kernels/gdn_flashinfer.py",
            '''        if self.use_state_pool:
            cache_indices_fi = self._prepare_dynamic_input(
                "decode_cache_indices", cache_indices
            )''',
            '''        if self.use_state_pool:
            cache_indices_i32 = (
                cache_indices
                if cache_indices.dtype == torch.int32
                else cache_indices.to(torch.int32)
            )
            cache_indices_fi = self._prepare_dynamic_input(
                "decode_cache_indices", cache_indices_i32
            )''',
        ),
        (
            "sm110.gdn_flashinfer_verify_i32",
            "srt/layers/attention/linear/kernels/gdn_flashinfer.py",
            '''        A_log_fi, dt_bias_fi = self._prepare_gate_parameters(A_log, dt_bias)
        cache_indices_fi = self._prepare_dynamic_input(
            "verify_cache_indices", cache_indices
        )''',
            '''        A_log_fi, dt_bias_fi = self._prepare_gate_parameters(A_log, dt_bias)
        cache_indices_i32 = (
            cache_indices
            if cache_indices.dtype == torch.int32
            else cache_indices.to(torch.int32)
        )
        cache_indices_fi = self._prepare_dynamic_input(
            "verify_cache_indices", cache_indices_i32
        )''',
        ),
        (
            "sm110.attention_hook_gdn_default",
            "srt/arg_groups/attention_hook.py",
            '''        and cfg.linear_attn_backend != "helion"
        and get_platform().is_sm100
        and cfg.mamba_ssm_dtype == "bfloat16"''',
            '''        and cfg.linear_attn_backend != "helion"
        and (get_platform().is_sm100 or get_platform().is_sm110)
        and cfg.mamba_ssm_dtype == "bfloat16"''',
        ),
        (
            "sm110.qwen4_exp_output_edit_init",
            "srt/models/qwen4_exp.py",
            """        self._ple_forward_batch = None
        self._ple_batch = None
        self._hc_norms = None""",
            """        self._ple_forward_batch = None
        self._ple_batch = None
        self._hc_norms = None
        self.register_buffer("_xts_attn_edit_b", None, persistent=False)
        self.register_buffer("_xts_attn_edit_neg_sbt", None, persistent=False)
        self.register_buffer("_xts_mlp_edit_b", None, persistent=False)
        self.register_buffer("_xts_mlp_edit_neg_sbt", None, persistent=False)""",
        ),
        (
            "sm110.qwen4_exp_output_edit_combine",
            "srt/models/qwen4_exp.py",
            """    def _attn_combine(self, hidden_states, residuals):
        if self._hc_norms is None:
            return self.attn_hyper_connection.combine(hidden_states, residuals)
        hidden_states, self._hc_norms.ffn_input = (
            self.attn_hyper_connection.combine_and_normalize(
                hidden_states, residuals, self.mlp_hyper_connection.hc_norm
            )
        )
        return hidden_states

    def _ffn_mix(self, residual):
        normalized_input = (
            self._hc_norms.ffn_input if self._hc_norms is not None else None
        )
        return self.mlp_hyper_connection.mix(
            residual, normalized_input=normalized_input
        )

    def _ffn_combine(self, hidden_states, residuals):
        if self._hc_norms is None:
            return self.mlp_hyper_connection.combine(hidden_states, residuals)""",
            """    def _attn_combine(self, hidden_states, residuals):
        if self._xts_attn_edit_b is not None:
            hidden_states = _apply_qwen4_output_edit(
                hidden_states, self._xts_attn_edit_b, self._xts_attn_edit_neg_sbt
            )
        if self._hc_norms is None:
            return self.attn_hyper_connection.combine(hidden_states, residuals)
        hidden_states, self._hc_norms.ffn_input = (
            self.attn_hyper_connection.combine_and_normalize(
                hidden_states, residuals, self.mlp_hyper_connection.hc_norm
            )
        )
        return hidden_states

    def _ffn_mix(self, residual):
        normalized_input = (
            self._hc_norms.ffn_input if self._hc_norms is not None else None
        )
        return self.mlp_hyper_connection.mix(
            residual, normalized_input=normalized_input
        )

    def _ffn_combine(self, hidden_states, residuals):
        if self._xts_mlp_edit_b is not None:
            hidden_states = _apply_qwen4_output_edit(
                hidden_states, self._xts_mlp_edit_b, self._xts_mlp_edit_neg_sbt
            )
        if self._hc_norms is None:
            return self.mlp_hyper_connection.combine(hidden_states, residuals)""",
        ),
        (
            "sm110.qwen4_exp_output_edit_helpers",
            "srt/models/qwen4_exp.py",
            """        return ffn_exit.finish(hidden_states)


class Qwen4ExpLinearDecoderLayer(""",
            """        return ffn_exit.finish(hidden_states)


def _apply_qwen4_output_edit(
    hidden_states: torch.Tensor,
    b: Optional[torch.Tensor],
    neg_sbt: Optional[torch.Tensor],
) -> torch.Tensor:
    if b is None or neg_sbt is None or hidden_states.numel() == 0:
        return hidden_states
    if b.dtype != hidden_states.dtype:
        b = b.to(dtype=hidden_states.dtype)
        neg_sbt = neg_sbt.to(dtype=hidden_states.dtype)
    if hidden_states.ndim == 2:
        return torch.addmm(hidden_states, torch.matmul(hidden_states, b), neg_sbt)
    return hidden_states + torch.matmul(torch.matmul(hidden_states, b), neg_sbt)


def _load_qwen4_output_edit(model: nn.Module) -> int:
    import os as _xts_oe_os

    def _set_edit_buf(mod: nn.Module, name: str, val: torch.Tensor) -> None:
        if hasattr(mod, name) and name not in mod._buffers:
            delattr(mod, name)
        mod.register_buffer(name, val, persistent=False)

    edit_path = _xts_oe_os.environ.get("XTS_QWEN4_OUTPUT_EDIT_PATH", "").strip()
    if not edit_path:
        return 0
    scale = float(_xts_oe_os.environ.get("XTS_QWEN4_OUTPUT_EDIT_SCALE", "1.0"))
    if scale == 0.0:
        logger.info("XTS Qwen4 output edit: disabled (XTS_QWEN4_OUTPUT_EDIT_SCALE=0)")
        return 0
    if not _xts_oe_os.path.isfile(edit_path):
        raise FileNotFoundError(
            f"XTS_QWEN4_OUTPUT_EDIT_PATH not found: {edit_path}"
        )
    from safetensors.torch import load_file as _xts_load_safetensors

    tensors = _xts_load_safetensors(edit_path, device="cpu")
    lm = getattr(model, "model", model)
    start_layer = getattr(lm, "start_layer", 0)
    end_layer = getattr(lm, "end_layer", len(lm.layers))
    n_layers = 0
    eff_s_seen = None
    for layer_id in range(start_layer, end_layer):
        layer = lm.layers[layer_id]
        pfx = f"model.language_model.layers.{layer_id}."
        attn_b_key = None
        for cand in (
            f"{pfx}linear_attn.out_proj.weight.B",
            f"{pfx}self_attn.o_proj.weight.B",
        ):
            if cand in tensors:
                attn_b_key = cand
                break
        exp_b_key = f"{pfx}mlp.experts.down_proj.B"
        sh_b_key = f"{pfx}mlp.shared_expert.down_proj.weight.B"
        has_exp = exp_b_key in tensors
        has_sh = sh_b_key in tensors
        if attn_b_key is None and not has_exp and not has_sh:
            continue
        ref_param = layer.attn_hyper_connection.hc_norm.weight
        dev = ref_param.device
        dtype = (
            ref_param.dtype
            if ref_param.dtype in (torch.bfloat16, torch.float16)
            else torch.bfloat16
        )
        if attn_b_key is not None:
            s_key = attn_b_key[:-2] + ".s"
            b_cpu = tensors[attn_b_key].float()
            eff_s = float(tensors[s_key].item()) * scale
            if b_cpu.ndim != 2 or b_cpu.shape[0] != layer.hidden_size:
                raise ValueError(
                    f"Unexpected output edit shape {tuple(b_cpu.shape)} for {attn_b_key}"
                )
            _set_edit_buf(
                layer, "_xts_attn_edit_b", b_cpu.to(device=dev, dtype=dtype).contiguous()
            )
            _set_edit_buf(
                layer,
                "_xts_attn_edit_neg_sbt",
                (-eff_s * b_cpu.T).to(device=dev, dtype=dtype).contiguous(),
            )
            eff_s_seen = eff_s
        if has_exp or has_sh:
            if has_exp and has_sh:
                b_exp = tensors[exp_b_key].float()
                b_sh = tensors[sh_b_key].float()
                s_exp = float(tensors[exp_b_key[:-2] + ".s"].item())
                s_sh = float(tensors[sh_b_key[:-2] + ".s"].item())
                if not torch.allclose(b_exp, b_sh, atol=1e-5) or abs(s_exp - s_sh) > 1e-5:
                    raise ValueError(
                        f"Layer {layer_id}: mlp.experts and mlp.shared_expert edit bases/strengths differ; "
                        "combined MLP output projection requires identical layer basis"
                    )
                b_cpu, raw_s = b_exp, s_exp
            elif has_exp:
                b_cpu = tensors[exp_b_key].float()
                raw_s = float(tensors[exp_b_key[:-2] + ".s"].item())
            else:
                b_cpu = tensors[sh_b_key].float()
                raw_s = float(tensors[sh_b_key[:-2] + ".s"].item())
            eff_s = raw_s * scale
            if b_cpu.ndim != 2 or b_cpu.shape[0] != layer.hidden_size:
                raise ValueError(
                    f"Unexpected output edit shape {tuple(b_cpu.shape)} for layer {layer_id} mlp"
                )
            _set_edit_buf(
                layer, "_xts_mlp_edit_b", b_cpu.to(device=dev, dtype=dtype).contiguous()
            )
            _set_edit_buf(
                layer,
                "_xts_mlp_edit_neg_sbt",
                (-eff_s * b_cpu.T).to(device=dev, dtype=dtype).contiguous(),
            )
            eff_s_seen = eff_s
        n_layers += 1
    logger.info(
        "XTS Qwen4 output edit: loaded %s (layers=%d, scale=%.3f, eff_s=%s)",
        edit_path,
        n_layers,
        scale,
        f"{eff_s_seen:.3f}" if eff_s_seen is not None else "n/a",
    )
    return n_layers


class Qwen4ExpLinearDecoderLayer(""",
        ),
        (
            "sm110.qwen4_exp_output_edit_load",
            "srt/models/qwen4_exp.py",
            """            if n:
                logger.info(
                    "Quantized %d HC mix modules to MXFP8 (last layer left BF16)",
                    n,
                )

        return loaded_params""",
            """            if n:
                logger.info(
                    "Quantized %d HC mix modules to MXFP8 (last layer left BF16)",
                    n,
                )

        _load_qwen4_output_edit(self)
        return loaded_params""",
        ),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sglang-python",
        default="/home/liuzhanyuan/xiaotu-sglang/python",
        help="Path containing the sglang/ package directory",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check status only")
    mode.add_argument("--apply", action="store_true", help="Apply patches")
    args = ap.parse_args()

    check_only = bool(args.check) and not bool(args.apply)
    py_root = Path(args.sglang_python).resolve()
    sglang_root = py_root / "sglang"
    if not sglang_root.is_dir():
        print(f"ERROR: {sglang_root} is not a directory", file=sys.stderr)
        return 2

    stats = PatchStats()
    copy_file(
        SCRIPT_DIR / "sm110_fp8_dense.py",
        sglang_root / "srt/layers/sm110_fp8_dense.py",
        "sm110.copy_fp8_dense_module",
        check_only=check_only,
        stats=stats,
    )

    for label, rel, old, new in get_compat_edits() + get_sm110_perf_edits():
        edit_file(
            sglang_root,
            rel,
            old,
            new,
            label,
            check_only=check_only,
            stats=stats,
        )

    for mod_name, fname, allow_kw in (
        ("xts_patch_dsv41_1214", "patch_dsv41_encoding_1214.py", "allow_missing_dsv41"),
        ("xts_patch_qwen4_serving_chat", "patch_qwen4_serving_chat.py", "allow_missing_target"),
        ("xts_patch_dsv41_output_edit", "patch_dsv41_output_edit.py", "allow_missing_target"),
        ("xts_patch_drop_cache_default", "patch_drop_cache_default.py", "allow_missing_target"),
    ):
        patcher = SCRIPT_DIR.parents[1] / "common" / "patches" / fname
        if not patcher.is_file():
            patcher = SCRIPT_DIR.parent / "tools" / fname
        spec = importlib.util.spec_from_file_location(mod_name, patcher)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load common patcher: {patcher}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        if mod.apply_or_check(sglang_root, check_only=check_only, **{allow_kw: True}) != 0:
            if check_only:
                stats.todo += 1
            else:
                stats.failed += 1

    print(
        f"Summary ({'check' if check_only else 'apply'}): "
        f"applied={stats.applied} skipped={stats.skipped} todo={stats.todo} failed={stats.failed}"
    )
    if stats.failed > 0:
        return 1
    if check_only and stats.todo > 0:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
