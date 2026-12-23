#!/usr/bin/env python3
"""Idempotent anchored patcher for SGLang (sgl-musa52) to support official
RadixArk/Qwen4-35B-A3B-NVFP4 on MTT S5000 (mp_31).

Usage:
  python3 patch_sglang_qwen4_s5000.py --sglang-root /path/to/sglang/python/sglang --check
  python3 patch_sglang_qwen4_s5000.py --sglang-root /path/to/sglang/python/sglang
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
    # 1. Register qwen4_moe / qwen4_moe_text / qwen4_moe_vision config classes
    # Note: transformers 5.x applies @dataclass_transform to PreTrainedConfig subclasses
    # lacking an explicit __init__; define __init__ explicitly on each subclass so
    # Qwen4Exp*Config.__init__ is preserved.
    PatchEntry(
        name="qwen4_moe_config_register",
        rel_path="srt/configs/qwen4_exp.py",
        marker="def __init__(self, *args, **kwargs):\n        super().__init__(*args, **kwargs)",
        old=(
            "# QFNMX 移植：向 transformers 注册 qwen4 自定义 config（否则 AutoConfig 不识别 model_type）\n"
            "try:\n"
            "    from transformers import AutoConfig as _AutoConfig\n\n"
            '    _AutoConfig.register("qwen4_exp", Qwen4ExpConfig, exist_ok=True)\n'
            '    _AutoConfig.register("qwen4_exp_text", Qwen4ExpTextConfig, exist_ok=True)\n'
            "except Exception as _e:  # pragma: no cover\n"
            '    print(f"[QFNMX] AutoConfig.register failed: {_e}", flush=True)\n'
        ),
        new=(
            "class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):\n"
            '    model_type = "qwen4_moe_vision"\n\n'
            "    def __init__(self, *args, **kwargs):\n"
            "        super().__init__(*args, **kwargs)\n\n\n"
            "class Qwen4MoeTextConfig(Qwen4ExpTextConfig):\n"
            '    model_type = "qwen4_moe_text"\n\n'
            "    def __init__(self, *args, **kwargs):\n"
            "        super().__init__(*args, **kwargs)\n\n\n"
            "class Qwen4MoeConfig(Qwen4ExpConfig):\n"
            '    model_type = "qwen4_moe"\n'
            "    sub_configs = {\n"
            '        "vision_config": Qwen4MoeVisionConfig,\n'
            '        "text_config": Qwen4MoeTextConfig,\n'
            "    }\n\n"
            "    def __init__(self, *args, **kwargs):\n"
            "        super().__init__(*args, **kwargs)\n\n\n"
            "# QFNMX 移植：向 transformers 注册 qwen4 自定义 config（否则 AutoConfig 不识别 model_type）\n"
            "try:\n"
            "    from transformers import AutoConfig as _AutoConfig\n\n"
            '    _AutoConfig.register("qwen4_exp", Qwen4ExpConfig, exist_ok=True)\n'
            '    _AutoConfig.register("qwen4_exp_text", Qwen4ExpTextConfig, exist_ok=True)\n'
            '    _AutoConfig.register("qwen4_moe", Qwen4MoeConfig, exist_ok=True)\n'
            '    _AutoConfig.register("qwen4_moe_text", Qwen4MoeTextConfig, exist_ok=True)\n'
            '    _AutoConfig.register("qwen4_moe_vision", Qwen4MoeVisionConfig, exist_ok=True)\n'
            "except Exception as _e:  # pragma: no cover\n"
            '    print(f"[QFNMX] AutoConfig.register failed: {_e}", flush=True)\n'
        ),
    ),
    # 2a. Draft MTP arch rewrite for Qwen4MoeForConditionalGeneration
    PatchEntry(
        name="model_config_qwen4_moe_mtp_draft",
        rel_path="srt/configs/model_config.py",
        marker='"Qwen4MoeForConditionalGeneration",\n        )',
        old=(
            "        if (\n"
            "            is_draft_model\n"
            '            and self.hf_config.architectures[0] == "Qwen4ExpForConditionalGeneration"\n'
            "        ):\n"
            '            self.hf_config.architectures[0] = "Qwen4ExpForCausalLMMTP"\n'
        ),
        new=(
            "        if is_draft_model and self.hf_config.architectures[0] in (\n"
            '            "Qwen4ExpForConditionalGeneration",\n'
            '            "Qwen4MoeForConditionalGeneration",\n'
            "        ):\n"
            '            self.hf_config.architectures[0] = "Qwen4ExpForCausalLMMTP"\n'
        ),
    ),
    # 2b. Multimodal arch list in model_config.py
    PatchEntry(
        name="model_config_qwen4_moe_mm_arch",
        rel_path="srt/configs/model_config.py",
        marker='    "Qwen4ExpForConditionalGeneration",\n    "Qwen4MoeForConditionalGeneration",\n',
        old=(
            '    "Qwen3_5MoeForConditionalGeneration",\n'
            '    "Qwen4ExpForConditionalGeneration",\n'
            '    "InternS2PreviewForConditionalGeneration",\n'
        ),
        new=(
            '    "Qwen3_5MoeForConditionalGeneration",\n'
            '    "Qwen4ExpForConditionalGeneration",\n'
            '    "Qwen4MoeForConditionalGeneration",\n'
            '    "InternS2PreviewForConditionalGeneration",\n'
        ),
    ),
    # 3. update_config.py vision head count mapping
    PatchEntry(
        name="update_config_qwen4_moe_vision",
        rel_path="srt/configs/update_config.py",
        marker='[model_config.hf_config, "vision_config", "qwen4_moe", "num_heads"]',
        old=(
            '        [model_config.hf_config, "vision_config", "qwen3_5_moe", "num_heads"],\n'
            '        [model_config.hf_config, "vision_config", "qwen4_exp", "num_heads"],\n'
            '        [model_config.hf_config, "vision_config", "qwen3_5", "num_heads"],\n'
        ),
        new=(
            '        [model_config.hf_config, "vision_config", "qwen3_5_moe", "num_heads"],\n'
            '        [model_config.hf_config, "vision_config", "qwen4_exp", "num_heads"],\n'
            '        [model_config.hf_config, "vision_config", "qwen4_moe", "num_heads"],\n'
            '        [model_config.hf_config, "vision_config", "qwen4_moe_vision", "num_heads"],\n'
            '        [model_config.hf_config, "vision_config", "qwen3_5", "num_heads"],\n'
        ),
    ),
    # 4. mrope_rope_index.py model_type support
    PatchEntry(
        name="mrope_rope_index_qwen4_moe",
        rel_path="srt/layers/rotary_embedding/mrope_rope_index.py",
        marker='"qwen4_moe",',
        old=(
            '                    "qwen3_5",\n'
            '                    "qwen3_5_moe",\n'
            '                    "qwen4_exp",\n'
            '                    "intern_s2_preview",\n'
        ),
        new=(
            '                    "qwen3_5",\n'
            '                    "qwen3_5_moe",\n'
            '                    "qwen4_exp",\n'
            '                    "qwen4_moe",\n'
            '                    "intern_s2_preview",\n'
        ),
    ),
    # 5. layernorm_sp.py SP architecture registration
    PatchEntry(
        name="layernorm_sp_qwen4_moe",
        rel_path="srt/layers/layernorm_sp.py",
        marker='"Qwen4MoeForConditionalGeneration",',
        old=(
            '        "Qwen3ForCausalLM",\n'
            '        "Qwen4ExpForCausalLM",\n'
            '        "Qwen4ExpForConditionalGeneration",\n'
        ),
        new=(
            '        "Qwen3ForCausalLM",\n'
            '        "Qwen4ExpForCausalLM",\n'
            '        "Qwen4ExpForConditionalGeneration",\n'
            '        "Qwen4MoeForCausalLM",\n'
            '        "Qwen4MoeForConditionalGeneration",\n'
        ),
    ),
    # 6. mm_utils.py
    PatchEntry(
        name="mm_utils_qwen4_moe",
        rel_path="srt/managers/mm_utils.py",
        marker='"Qwen4MoeForConditionalGeneration",',
        old=(
            '        "Qwen3_5MoeForConditionalGeneration",\n'
            '        "Qwen4ExpForConditionalGeneration",\n'
            '        "KimiK25ForConditionalGeneration",\n'
        ),
        new=(
            '        "Qwen3_5MoeForConditionalGeneration",\n'
            '        "Qwen4ExpForConditionalGeneration",\n'
            '        "Qwen4MoeForConditionalGeneration",\n'
            '        "KimiK25ForConditionalGeneration",\n'
        ),
    ),
    # 7. multimodal_processor.py language_only skip
    PatchEntry(
        name="multimodal_processor_qwen4_moe",
        rel_path="srt/managers/multimodal_processor.py",
        marker='("Qwen4Exp", "Qwen4Moe")',
        old=(
            '    _archs = getattr(hf_config, "architectures", None) or []\n'
            '    if any(str(a).startswith("Qwen4Exp") for a in _archs) and getattr(\n'
            '        server_args, "language_only", False\n'
            "    ):\n"
            "        return None\n"
        ),
        new=(
            '    _archs = getattr(hf_config, "architectures", None) or []\n'
            '    if any(str(a).startswith(("Qwen4Exp", "Qwen4Moe")) for a in _archs) and getattr(\n'
            '        server_args, "language_only", False\n'
            "    ):\n"
            "        return None\n"
        ),
    ),
    # 8a. qwen_vl.py import
    PatchEntry(
        name="qwen_vl_import_qwen4_moe",
        rel_path="srt/multimodal/processors/qwen_vl.py",
        marker="Qwen4MoeForConditionalGeneration",
        old=(
            "from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration\n"
            "from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP\n"
        ),
        new=(
            "from sglang.srt.models.qwen4_exp import (\n"
            "    Qwen4ExpForConditionalGeneration,\n"
            "    Qwen4MoeForConditionalGeneration,\n"
            ")\n"
            "from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP\n"
        ),
    ),
    # 8b. qwen_vl.py models list
    PatchEntry(
        name="qwen_vl_models_qwen4_moe",
        rel_path="srt/multimodal/processors/qwen_vl.py",
        marker="        Qwen4MoeForConditionalGeneration,\n",
        old=(
            "        Qwen3_5ForCausalLMMTP,\n"
            "        Qwen4ExpForConditionalGeneration,\n"
            "        Qwen4ExpForCausalLMMTP,\n"
        ),
        new=(
            "        Qwen3_5ForCausalLMMTP,\n"
            "        Qwen4ExpForConditionalGeneration,\n"
            "        Qwen4MoeForConditionalGeneration,\n"
            "        Qwen4ExpForCausalLMMTP,\n"
        ),
    ),
    # 8c. qwen_vl.py model_type tuple 1 (get_rope_index fast path)
    PatchEntry(
        name="qwen_vl_model_type_tuple1",
        rel_path="srt/multimodal/processors/qwen_vl.py",
        marker='"qwen4_exp",\n            "qwen4_moe",\n            "intern_s2_preview",\n        ):\n            return None',
        old=(
            '        if self.model_type not in (\n'
            '            "qwen3_vl",\n'
            '            "qwen3_vl_moe",\n'
            '            "qwen3_5",\n'
            '            "qwen3_5_moe",\n'
            '            "qwen4_exp",\n'
            '            "intern_s2_preview",\n'
            "        ):\n"
            "            return None\n"
        ),
        new=(
            '        if self.model_type not in (\n'
            '            "qwen3_vl",\n'
            '            "qwen3_vl_moe",\n'
            '            "qwen3_5",\n'
            '            "qwen3_5_moe",\n'
            '            "qwen4_exp",\n'
            '            "qwen4_moe",\n'
            '            "intern_s2_preview",\n'
            "        ):\n"
            "            return None\n"
        ),
    ),
    # 8d. qwen_vl.py model_type tuple 2 (video timestamps)
    PatchEntry(
        name="qwen_vl_model_type_list2",
        rel_path="srt/multimodal/processors/qwen_vl.py",
        marker='"qwen4_exp",\n                "qwen4_moe",\n                "intern_s2_preview",\n            ]\n            and video_timestamps',
        old=(
            '            self.model_type\n'
            "            in [\n"
            '                "qwen3_vl",\n'
            '                "qwen3_vl_moe",\n'
            '                "qwen3_5",\n'
            '                "qwen3_5_moe",\n'
            '                "qwen4_exp",\n'
            '                "intern_s2_preview",\n'
            "            ]\n"
            "            and video_timestamps is not None\n"
        ),
        new=(
            '            self.model_type\n'
            "            in [\n"
            '                "qwen3_vl",\n'
            '                "qwen3_vl_moe",\n'
            '                "qwen3_5",\n'
            '                "qwen3_5_moe",\n'
            '                "qwen4_exp",\n'
            '                "qwen4_moe",\n'
            '                "intern_s2_preview",\n'
            "            ]\n"
            "            and video_timestamps is not None\n"
        ),
    ),
    # 8e. qwen_vl.py model_type tuple 3 (process_and_combine_mm_data)
    PatchEntry(
        name="qwen_vl_model_type_tuple3",
        rel_path="srt/multimodal/processors/qwen_vl.py",
        marker='"qwen4_exp",\n            "qwen4_moe",\n            "intern_s2_preview",\n        ):\n            mm_items',
        old=(
            '        if self.hf_config.model_type in (\n'
            '            "qwen3_vl",\n'
            '            "qwen3_vl_moe",\n'
            '            "qwen3_5",\n'
            '            "qwen3_5_moe",\n'
            '            "qwen4_exp",\n'
            '            "intern_s2_preview",\n'
            "        ):\n"
            "            mm_items, input_ids, ret = self.process_and_combine_mm_data(\n"
        ),
        new=(
            '        if self.hf_config.model_type in (\n'
            '            "qwen3_vl",\n'
            '            "qwen3_vl_moe",\n'
            '            "qwen3_5",\n'
            '            "qwen3_5_moe",\n'
            '            "qwen4_exp",\n'
            '            "qwen4_moe",\n'
            '            "intern_s2_preview",\n'
            "        ):\n"
            "            mm_items, input_ids, ret = self.process_and_combine_mm_data(\n"
        ),
    ),
    # 9. base_processor.py safe tokenizer attr access when processor is a tokenizer
    PatchEntry(
        name="base_processor_tokenizer_fallback",
        rel_path="srt/multimodal/processors/base_processor.py",
        marker='getattr(processor, "tokenizer", processor).convert_ids_to_tokens',
        old="        return processor.tokenizer.convert_ids_to_tokens([token])[0]\n",
        new='        return getattr(processor, "tokenizer", processor).convert_ids_to_tokens([token])[0]\n',
    ),
    # 10. server_args.py allow --language-only for Qwen4Exp/Qwen4Moe
    PatchEntry(
        name="server_args_language_only_qwen4",
        rel_path="srt/server_args.py",
        marker='            "Qwen4MoeForConditionalGeneration",\n',
        old=(
            '            "Qwen3_5ForConditionalGeneration",\n'
            '            "Qwen3_5MoeForConditionalGeneration",\n'
            '            "InternS2PreviewForConditionalGeneration",\n'
        ),
        new=(
            '            "Qwen3_5ForConditionalGeneration",\n'
            '            "Qwen3_5MoeForConditionalGeneration",\n'
            '            "Qwen4ExpForConditionalGeneration",\n'
            '            "Qwen4MoeForConditionalGeneration",\n'
            '            "InternS2PreviewForConditionalGeneration",\n'
        ),
    ),
    # 11a. qwen3_5.py _QWEN3_5_MOE_TEXT_MODEL_TYPES
    PatchEntry(
        name="qwen3_5_moe_text_types_const",
        rel_path="srt/models/qwen3_5.py",
        marker='"qwen4_moe_text"',
        old='_QWEN3_5_MOE_TEXT_MODEL_TYPES = ("qwen3_5_moe_text", "qwen4_exp_text")\n',
        new='_QWEN3_5_MOE_TEXT_MODEL_TYPES = ("qwen3_5_moe_text", "qwen4_exp_text", "qwen4_moe_text")\n',
    ),
    # 11b. qwen3_5.py use _QWEN3_5_MOE_TEXT_MODEL_TYPES in Qwen3_5LinearDecoderLayer
    PatchEntry(
        name="qwen3_5_linear_layer_use_moe_types",
        rel_path="srt/models/qwen3_5.py",
        marker="if config.model_type in _QWEN3_5_MOE_TEXT_MODEL_TYPES:",
        old='        if config.model_type in ("qwen3_5_moe_text", "qwen4_exp_text"):\n',
        new="        if config.model_type in _QWEN3_5_MOE_TEXT_MODEL_TYPES:\n",
    ),
    # 11c. qwen3_5.py use _QWEN3_5_MOE_TEXT_MODEL_TYPES in Qwen3_5AttentionDecoderLayer
    PatchEntry(
        name="qwen3_5_attn_layer_use_moe_types",
        rel_path="srt/models/qwen3_5.py",
        marker="elif config.model_type in _QWEN3_5_MOE_TEXT_MODEL_TYPES:",
        old='        elif config.model_type in ("qwen3_5_moe_text", "qwen4_exp_text"):\n',
        new="        elif config.model_type in _QWEN3_5_MOE_TEXT_MODEL_TYPES:\n",
    ),
    # 11d. qwen3_5.py use _QWEN3_5_MOE_TEXT_MODEL_TYPES in _maybe_autodisable_shared_experts_fusion
    PatchEntry(
        name="qwen3_5_shared_expert_fusion_use_moe_types",
        rel_path="srt/models/qwen3_5.py",
        marker="            config.model_type in _QWEN3_5_MOE_TEXT_MODEL_TYPES\n",
        old='            config.model_type in ("qwen3_5_moe_text", "qwen4_exp_text")\n',
        new="            config.model_type in _QWEN3_5_MOE_TEXT_MODEL_TYPES\n",
    ),
    # 12a. qwen4_exp.py release params_dict right after load loop
    PatchEntry(
        name="qwen4_exp_load_weights_clear_params",
        rel_path="srt/models/qwen4_exp.py",
        marker="params_dict.clear()",
        old=(
            "        for module in self.modules():\n"
            "            if isinstance(module, Qwen3_5GatedDeltaNet):\n"
            "                # QFNMX skip finalize: 0.5.16 的 GDN 无 fused in-proj（不改变其计算路径）\n"
            '                _fin = getattr(module, "finalize_fused_in_proj", None)\n'
            "                if _fin is not None:\n"
            "                    _fin()\n\n"
            "        self._qfnmx_maybe_quantize_lm_head_fp8()\n"
        ),
        new=(
            "        params_dict.clear()\n\n"
            "        for module in self.modules():\n"
            "            if isinstance(module, Qwen3_5GatedDeltaNet):\n"
            "                # QFNMX skip finalize: 0.5.16 的 GDN 无 fused in-proj（不改变其计算路径）\n"
            '                _fin = getattr(module, "finalize_fused_in_proj", None)\n'
            "                if _fin is not None:\n"
            "                    _fin()\n\n"
            "        self._qfnmx_maybe_quantize_lm_head_fp8()\n"
        ),
    ),
    # 12b. qwen4_exp.py Qwen4MoeForConditionalGeneration EntryClass alias
    PatchEntry(
        name="qwen4_exp_entryclass_qwen4_moe",
        rel_path="srt/models/qwen4_exp.py",
        marker="class Qwen4MoeForConditionalGeneration(",
        old="EntryClass = [Qwen4ExpForConditionalGeneration]\n",
        new=(
            "class Qwen4MoeForConditionalGeneration(Qwen4ExpForConditionalGeneration):\n"
            '    """Alias for official Qwen4-MoE checkpoints (architectures=["Qwen4MoeForConditionalGeneration"])."""\n\n\n'
            "EntryClass = [Qwen4ExpForConditionalGeneration, Qwen4MoeForConditionalGeneration]\n"
        ),
    ),
    # 13. qwen2_moe.py CRITICAL GUARD: never run MXFP4 kernel on NVFP4 weights
    PatchEntry(
        name="qwen2_moe_guard_nvfp4",
        rel_path="srt/models/qwen2_moe.py",
        marker="XTS_GUARD_NVFP4_FROM_MXFP4_KERNEL",
        old=(
            "    st = _QFNMX_MOEK\n"
            '    if st["bad"] or os.environ.get("QFNMX_MOE_KERNEL", "1") != "1":\n'
            "        return None\n"
        ),
        new=(
            "    # XTS_GUARD_NVFP4_FROM_MXFP4_KERNEL: NVFP4 uses E4M3 g16 scales + weight_scale_2;\n"
            "    # never run the MXFP4 E8M0 g32 kernel on NVFP4 weights.\n"
            '    if getattr(experts, "w13_weight_scale_2", None) is not None:\n'
            "        return None\n"
            '    if type(getattr(experts, "quant_method", None)).__name__ == "ModelOptNvFp4FusedMoEMethod":\n'
            "        return None\n"
            "    st = _QFNMX_MOEK\n"
            '    if st["bad"] or os.environ.get("QFNMX_MOE_KERNEL", "1") != "1":\n'
            "        return None\n"
        ),
    ),
    # 14a. modelopt_quant.py imports
    PatchEntry(
        name="modelopt_quant_musa_imports",
        rel_path="srt/layers/quantization/modelopt_quant.py",
        marker="from sglang.srt.utils.device import get_device_capability, is_cuda, is_musa",
        old=(
            "import copy\n"
            "import logging\n"
            "from functools import lru_cache\n"
            "from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple\n\n"
            "import regex as re\n"
            "import torch\n"
            "from torch.nn.parameter import Parameter\n"
        ),
        new=(
            "import copy\n"
            "import ctypes\n"
            "import logging\n"
            "import os\n"
            "from functools import lru_cache\n"
            "from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple\n\n"
            "import regex as re\n"
            "import torch\n"
            "import torch.nn.functional as F\n"
            "from torch.nn.parameter import Parameter\n"
        ),
    ),
    PatchEntry(
        name="modelopt_quant_import_is_musa",
        rel_path="srt/layers/quantization/modelopt_quant.py",
        marker="from sglang.srt.utils.device import get_device_capability, is_cuda, is_musa",
        old="from sglang.srt.utils.device import get_device_capability, is_cuda\n",
        new="from sglang.srt.utils.device import get_device_capability, is_cuda, is_musa\n",
    ),
    # 14b. modelopt_quant.py _MUSA_NVFP4_MOE_STATE + _get_musa_nvfp4_moe_lib
    PatchEntry(
        name="modelopt_quant_musa_nvfp4_lib_loader",
        rel_path="srt/layers/quantization/modelopt_quant.py",
        marker="def _get_musa_nvfp4_moe_lib():",
        old=(
            "if TYPE_CHECKING:\n"
            "    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE\n"
            "    from sglang.srt.layers.moe.token_dispatcher import (\n"
            "        CombineInput,\n"
            "        StandardDispatchOutput,\n"
            "    )\n"
            "    from sglang.srt.models.utils import WeightsMapper\n"
        ),
        new=(
            "if TYPE_CHECKING:\n"
            "    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE\n"
            "    from sglang.srt.layers.moe.token_dispatcher import (\n"
            "        CombineInput,\n"
            "        StandardDispatchOutput,\n"
            "    )\n"
            "    from sglang.srt.models.utils import WeightsMapper\n\n\n"
            "_MUSA_NVFP4_MOE_STATE: Dict[str, Any] = {\n"
            '    "lib": None,\n'
            '    "act_buf": {},\n'
            '    "w13_scratch": {},\n'
            '    "w2_scratch": {},\n'
            "}\n\n\n"
            "def _get_musa_nvfp4_moe_lib():\n"
            '    lib = _MUSA_NVFP4_MOE_STATE["lib"]\n'
            "    if lib is None:\n"
            "        search_dirs = []\n"
            '        env_dir = os.environ.get("QFNMX_SO_DIR")\n'
            "        if env_dir:\n"
            "            search_dirs.append(env_dir)\n"
            "        search_dirs.extend(\n"
            "            [\n"
            '                "/h/musa52_qwen4_so",\n'
            '                "/home/mccuseradmin/s5000/musa52_qwen4_so",\n'
            '                "/h/musa52_so",\n'
            '                "/home/mccuseradmin/s5000/musa52_so",\n'
            "            ]\n"
            "        )\n"
            "        so_path = None\n"
            "        for d in search_dirs:\n"
            '            cand = os.path.join(d, "libmusa_nvfp4_moe.so")\n'
            "            if os.path.isfile(cand):\n"
            "                so_path = cand\n"
            "                break\n"
            "        if not so_path:\n"
            "            raise RuntimeError(\n"
            '                f"libmusa_nvfp4_moe.so not found in {search_dirs}"\n'
            "            )\n"
            "        lib = ctypes.CDLL(so_path)\n"
            "        lib.musa_nvfp4_moe_forward.argtypes = [ctypes.c_uint64] * 12 + [\n"
            "            ctypes.c_int\n"
            "        ] * 6\n"
            "        lib.musa_nvfp4_moe_forward.restype = ctypes.c_int\n"
            "        lib.musa_nvfp4_dequant_mat.argtypes = [\n"
            "            ctypes.c_uint64,\n"
            "            ctypes.c_uint64,\n"
            "            ctypes.c_uint64,\n"
            "            ctypes.c_float,\n"
            "            ctypes.c_uint64,\n"
            "            ctypes.c_int,\n"
            "            ctypes.c_int,\n"
            "        ]\n"
            "        lib.musa_nvfp4_dequant_mat.restype = ctypes.c_int\n"
            '        _MUSA_NVFP4_MOE_STATE["lib"] = lib\n'
            "    return lib\n"
        ),
    ),
    # 14c. ModelOptNvFp4FusedMoEMethod.__init__
    PatchEntry(
        name="modelopt_nvfp4_moe_init_musa",
        rel_path="srt/layers/quantization/modelopt_quant.py",
        marker="self._use_musa_nvfp4 = is_musa()",
        old=(
            "class ModelOptNvFp4FusedMoEMethod(FusedMoEMethodBase):\n"
            '    """\n'
            "       MoE Method for FP4 Quantization with Blockscales and PerTensorScales\n"
            "    Args:\n"
            "        quant_config: NVFP4 Quant Config\n"
            '    """\n\n'
            "    def __init__(self, quant_config: ModelOptFp4Config):\n"
            "        self.quant_config = quant_config\n"
            "        moe_runner_backend = get_moe_runner_backend()\n"
            "        self._lora_marlin = moe_runner_backend.is_lora_marlin()\n"
            "        if moe_runner_backend.is_lora() and not self._lora_marlin:\n"
            "            raise ValueError(\n"
            '                "NVFP4 MoE LoRA requires --moe-runner-backend lora_marlin."\n'
            "            )\n"
            "        if (moe_runner_backend.is_auto() or moe_runner_backend.is_lora()) and is_cuda():\n"
            "            capability = get_device_capability()\n"
            "            use_marlin_fallback = (8, 0) <= capability < (10, 0)\n"
            "        else:\n"
            "            use_marlin_fallback = moe_runner_backend.is_marlin()\n"
            "        if not get_platform().is_blackwell and not use_marlin_fallback:\n"
            "            raise ValueError(\n"
            '                "Current platform does not support NVFP4"\n'
            '                " quantization with the selected MoE backend. Please use "\n'
            '                "Blackwell and above, or use moe_runner_backend=marlin on SM80+."\n'
            "            )\n"
            "        self.enable_flashinfer_trtllm_moe = (\n"
            "            get_moe_runner_backend().is_flashinfer_trtllm()\n"
            "            or get_moe_runner_backend().is_flashinfer_trtllm_routed()\n"
            "        )\n"
            "        # MegaMoE consumes canonical W13 directly, regardless of the nominal\n"
            "        # runner.\n"
            "        self.use_flashinfer_trtllm_weight_layout = (\n"
            "            self.enable_flashinfer_trtllm_moe and not get_moe_a2a_backend().is_megamoe()\n"
            "        )\n"
        ),
        new=(
            "class ModelOptNvFp4FusedMoEMethod(FusedMoEMethodBase):\n"
            '    """\n'
            "       MoE Method for FP4 Quantization with Blockscales and PerTensorScales\n"
            "    Args:\n"
            "        quant_config: NVFP4 Quant Config\n"
            '    """\n\n'
            "    def __init__(self, quant_config: ModelOptFp4Config):\n"
            "        self.quant_config = quant_config\n"
            "        self._use_musa_nvfp4 = is_musa()\n"
            "        if self._use_musa_nvfp4:\n"
            "            self._lora_marlin = False\n"
            "            self.enable_flashinfer_trtllm_moe = False\n"
            "            self.use_flashinfer_trtllm_weight_layout = False\n"
            "        else:\n"
            "            moe_runner_backend = get_moe_runner_backend()\n"
            "            self._lora_marlin = moe_runner_backend.is_lora_marlin()\n"
            "            if moe_runner_backend.is_lora() and not self._lora_marlin:\n"
            "                raise ValueError(\n"
            '                    "NVFP4 MoE LoRA requires --moe-runner-backend lora_marlin."\n'
            "                )\n"
            "            if (\n"
            "                moe_runner_backend.is_auto() or moe_runner_backend.is_lora()\n"
            "            ) and is_cuda():\n"
            "                capability = get_device_capability()\n"
            "                use_marlin_fallback = (8, 0) <= capability < (10, 0)\n"
            "            else:\n"
            "                use_marlin_fallback = moe_runner_backend.is_marlin()\n"
            "            if not get_platform().is_blackwell and not use_marlin_fallback:\n"
            "                raise ValueError(\n"
            '                    "Current platform does not support NVFP4"\n'
            '                    " quantization with the selected MoE backend. Please use "\n'
            '                    "Blackwell and above, or use moe_runner_backend=marlin on SM80+."\n'
            "                )\n"
            "            self.enable_flashinfer_trtllm_moe = (\n"
            "                get_moe_runner_backend().is_flashinfer_trtllm()\n"
            "                or get_moe_runner_backend().is_flashinfer_trtllm_routed()\n"
            "            )\n"
            "            # MegaMoE consumes canonical W13 directly, regardless of the nominal\n"
            "            # runner.\n"
            "            self.use_flashinfer_trtllm_weight_layout = (\n"
            "                self.enable_flashinfer_trtllm_moe\n"
            "                and not get_moe_a2a_backend().is_megamoe()\n"
            "            )\n"
        ),
    ),
    # 14d. ModelOptNvFp4FusedMoEMethod.create_weights
    PatchEntry(
        name="modelopt_nvfp4_moe_create_weights_musa",
        rel_path="srt/layers/quantization/modelopt_quant.py",
        marker="def _musa_scale_weight_loader(",
        old=(
            "        weight_dtype = torch.uint8\n"
            "        weight_scale_dtype = torch.float8_e4m3fn\n"
            "        weight_loader = self.prepare_weight_loader(\n"
            '            layer, extra_weight_attrs.get("weight_loader")\n'
            "        )\n"
            "        moe_runner_backend = get_moe_runner_backend()\n"
            "        if moe_runner_backend.is_flashinfer_megamoe():\n"
            "            from sglang.srt.layers.moe.flashinfer_megamoe import (\n"
            "                make_nvfp4_megamoe_weight_loader,\n"
            "            )\n\n"
            "            weight_loader = make_nvfp4_megamoe_weight_loader(layer, weight_loader)\n"
            "        # GEMM 1\n"
            "        num_shards = 2 if layer.moe_runner_config.is_gated else 1\n\n"
            "        w13_weight = ModelWeightParameter(\n"
            "            data=torch.empty(\n"
            "                layer.num_local_experts,\n"
            "                num_shards * intermediate_size_per_partition,\n"
            "                # 2 fp4 items are packed in the input dimension\n"
            "                hidden_size // 2,\n"
            "                dtype=weight_dtype,\n"
            "            ),\n"
            "            input_dim=1,\n"
            "            output_dim=2,\n"
            "            weight_loader=weight_loader,\n"
            "        )\n"
            '        layer.register_parameter("w13_weight", w13_weight)\n\n'
            "        # GEMM 2\n"
            "        w2_weight = ModelWeightParameter(\n"
            "            data=torch.empty(\n"
            "                layer.num_local_experts,\n"
            "                hidden_size,\n"
            "                # 2 fp4 items are packed in the input dimension\n"
            "                intermediate_size_per_partition // 2,\n"
            "                dtype=weight_dtype,\n"
            "            ),\n"
            "            input_dim=1,\n"
            "            output_dim=2,\n"
            "            weight_loader=weight_loader,\n"
            "        )\n"
            '        layer.register_parameter("w2_weight", w2_weight)\n\n'
            "        w13_weight_scale = ModelWeightParameter(\n"
            "            data=torch.empty(\n"
            "                layer.num_local_experts,\n"
            "                num_shards * intermediate_size_per_partition,\n"
            "                hidden_size // self.quant_config.group_size,\n"
            "                dtype=weight_scale_dtype,\n"
            "            ),\n"
            "            input_dim=1,\n"
            "            output_dim=2,\n"
            "            weight_loader=weight_loader,\n"
            "        )\n"
            '        layer.register_parameter("w13_weight_scale", w13_weight_scale)\n\n'
            "        # AUTO is resolved later in create_moe_runner(); process_weights_after_loading()\n"
            "        # rebinds the swizzled scales for every backend that reads them.\n"
            "        skip_swizzled_blockscales = (\n"
            "            self.enable_flashinfer_trtllm_moe\n"
            "            or moe_runner_backend.is_flashinfer_megamoe()\n"
            "            or moe_runner_backend.is_marlin()\n"
            "            or moe_runner_backend.is_lora_marlin()\n"
            "            or moe_runner_backend.is_auto()\n"
            "        )\n"
            "        if skip_swizzled_blockscales:\n"
            "            layer.w13_blockscale_swizzled = None\n"
            "        else:\n"
            "            layer.w13_blockscale_swizzled = Parameter(\n"
            "                swizzle_blockscale(layer.w13_weight_scale), requires_grad=False\n"
            "            )\n\n"
            "        w2_weight_scale = ModelWeightParameter(\n"
            "            data=torch.empty(\n"
            "                layer.num_local_experts,\n"
            "                hidden_size,\n"
            "                intermediate_size_per_partition // self.quant_config.group_size,\n"
            "                dtype=weight_scale_dtype,\n"
            "            ),\n"
            "            input_dim=1,\n"
            "            output_dim=2,\n"
            "            weight_loader=weight_loader,\n"
            "        )\n"
        ),
        new=(
            "        weight_dtype = torch.uint8\n"
            "        weight_scale_dtype = (\n"
            "            torch.uint8 if self._use_musa_nvfp4 else torch.float8_e4m3fn\n"
            "        )\n"
            "        weight_loader = self.prepare_weight_loader(\n"
            '            layer, extra_weight_attrs.get("weight_loader")\n'
            "        )\n"
            "        scale_weight_loader = weight_loader\n"
            "        if self._use_musa_nvfp4:\n\n"
            "            def _musa_scale_weight_loader(param, loaded_weight, *args, **kwargs):\n"
            "                if (\n"
            "                    loaded_weight.dtype == torch.float8_e4m3fn\n"
            "                    and param.dtype == torch.uint8\n"
            "                ):\n"
            "                    loaded_weight = loaded_weight.view(torch.uint8)\n"
            "                elif param.dtype == torch.uint8 and loaded_weight.dtype != torch.uint8:\n"
            "                    loaded_weight = loaded_weight.to(torch.float8_e4m3fn).view(\n"
            "                        torch.uint8\n"
            "                    )\n"
            "                return weight_loader(param, loaded_weight, *args, **kwargs)\n\n"
            "            scale_weight_loader = _musa_scale_weight_loader\n"
            "        moe_runner_backend = get_moe_runner_backend()\n"
            "        if not self._use_musa_nvfp4 and moe_runner_backend.is_flashinfer_megamoe():\n"
            "            from sglang.srt.layers.moe.flashinfer_megamoe import (\n"
            "                make_nvfp4_megamoe_weight_loader,\n"
            "            )\n\n"
            "            weight_loader = make_nvfp4_megamoe_weight_loader(layer, weight_loader)\n"
            "        # GEMM 1\n"
            "        num_shards = 2 if layer.moe_runner_config.is_gated else 1\n\n"
            "        w13_weight = ModelWeightParameter(\n"
            "            data=torch.empty(\n"
            "                layer.num_local_experts,\n"
            "                num_shards * intermediate_size_per_partition,\n"
            "                # 2 fp4 items are packed in the input dimension\n"
            "                hidden_size // 2,\n"
            "                dtype=weight_dtype,\n"
            "            ),\n"
            "            input_dim=1,\n"
            "            output_dim=2,\n"
            "            weight_loader=weight_loader,\n"
            "        )\n"
            '        layer.register_parameter("w13_weight", w13_weight)\n\n'
            "        # GEMM 2\n"
            "        w2_weight = ModelWeightParameter(\n"
            "            data=torch.empty(\n"
            "                layer.num_local_experts,\n"
            "                hidden_size,\n"
            "                # 2 fp4 items are packed in the input dimension\n"
            "                intermediate_size_per_partition // 2,\n"
            "                dtype=weight_dtype,\n"
            "            ),\n"
            "            input_dim=1,\n"
            "            output_dim=2,\n"
            "            weight_loader=weight_loader,\n"
            "        )\n"
            '        layer.register_parameter("w2_weight", w2_weight)\n\n'
            "        w13_weight_scale = ModelWeightParameter(\n"
            "            data=torch.empty(\n"
            "                layer.num_local_experts,\n"
            "                num_shards * intermediate_size_per_partition,\n"
            "                hidden_size // self.quant_config.group_size,\n"
            "                dtype=weight_scale_dtype,\n"
            "            ),\n"
            "            input_dim=1,\n"
            "            output_dim=2,\n"
            "            weight_loader=scale_weight_loader,\n"
            "        )\n"
            '        layer.register_parameter("w13_weight_scale", w13_weight_scale)\n\n'
            "        # AUTO is resolved later in create_moe_runner(); process_weights_after_loading()\n"
            "        # rebinds the swizzled scales for every backend that reads them.\n"
            "        skip_swizzled_blockscales = (\n"
            "            self._use_musa_nvfp4\n"
            "            or self.enable_flashinfer_trtllm_moe\n"
            "            or moe_runner_backend.is_flashinfer_megamoe()\n"
            "            or moe_runner_backend.is_marlin()\n"
            "            or moe_runner_backend.is_lora_marlin()\n"
            "            or moe_runner_backend.is_auto()\n"
            "        )\n"
            "        if skip_swizzled_blockscales:\n"
            "            layer.w13_blockscale_swizzled = None\n"
            "        else:\n"
            "            layer.w13_blockscale_swizzled = Parameter(\n"
            "                swizzle_blockscale(layer.w13_weight_scale), requires_grad=False\n"
            "            )\n\n"
            "        w2_weight_scale = ModelWeightParameter(\n"
            "            data=torch.empty(\n"
            "                layer.num_local_experts,\n"
            "                hidden_size,\n"
            "                intermediate_size_per_partition // self.quant_config.group_size,\n"
            "                dtype=weight_scale_dtype,\n"
            "            ),\n"
            "            input_dim=1,\n"
            "            output_dim=2,\n"
            "            weight_loader=scale_weight_loader,\n"
            "        )\n"
        ),
    ),
    # 14e. ModelOptNvFp4FusedMoEMethod.process_weights_after_loading
    PatchEntry(
        name="modelopt_nvfp4_moe_process_weights_musa",
        rel_path="srt/layers/quantization/modelopt_quant.py",
        marker="layer._musa_gs13_list = layer.w13_weight_scale_2.data.detach().cpu().tolist()",
        old=(
            '        if getattr(layer, "inference_moe_w13_interleaved", False) and not getattr(\n'
            '            layer, "_w13_deinterleaved", False\n'
            "        ):\n"
            "            up_first = self.use_flashinfer_trtllm_weight_layout\n"
            "            layer.w13_weight.data = deinterleave_w13(\n"
            "                layer.w13_weight.data, up_first=up_first\n"
            "            )\n"
            "            layer.w13_weight_scale.data = deinterleave_w13(\n"
            "                layer.w13_weight_scale.data, up_first=up_first\n"
            "            )\n"
            "            layer._w13_deinterleaved = True\n\n"
            "        if get_moe_a2a_backend().is_megamoe():\n"
        ),
        new=(
            '        if getattr(layer, "inference_moe_w13_interleaved", False) and not getattr(\n'
            '            layer, "_w13_deinterleaved", False\n'
            "        ):\n"
            "            up_first = self.use_flashinfer_trtllm_weight_layout\n"
            "            layer.w13_weight.data = deinterleave_w13(\n"
            "                layer.w13_weight.data, up_first=up_first\n"
            "            )\n"
            "            layer.w13_weight_scale.data = deinterleave_w13(\n"
            "                layer.w13_weight_scale.data, up_first=up_first\n"
            "            )\n"
            "            layer._w13_deinterleaved = True\n\n"
            "        if self._use_musa_nvfp4:\n"
            "            layer.w13_weight.data = layer.w13_weight.data.contiguous()\n"
            "            layer.w2_weight.data = layer.w2_weight.data.contiguous()\n"
            "            w13_sc = layer.w13_weight_scale.data\n"
            "            if w13_sc.dtype != torch.uint8:\n"
            "                w13_sc = w13_sc.view(torch.uint8)\n"
            "            layer.w13_weight_scale.data = w13_sc.contiguous()\n"
            "            w2_sc = layer.w2_weight_scale.data\n"
            "            if w2_sc.dtype != torch.uint8:\n"
            "                w2_sc = w2_sc.view(torch.uint8)\n"
            "            layer.w2_weight_scale.data = w2_sc.contiguous()\n"
            "            gs13 = layer.w13_weight_scale_2.data.to(torch.float32)\n"
            "            if gs13.dim() == 1:\n"
            "                gs13 = gs13.unsqueeze(-1).expand(-1, 2).contiguous()\n"
            "            elif gs13.dim() == 2 and gs13.shape[1] == 1:\n"
            "                gs13 = gs13.expand(-1, 2).contiguous()\n"
            "            layer.w13_weight_scale_2.data = gs13.contiguous()\n"
            "            layer.w2_weight_scale_2.data = (\n"
            "                layer.w2_weight_scale_2.data.to(torch.float32)\n"
            "                .reshape(-1)\n"
            "                .contiguous()\n"
            "            )\n"
            "            layer._musa_gs13_list = layer.w13_weight_scale_2.data.detach().cpu().tolist()\n"
            "            layer._musa_gs2_list = layer.w2_weight_scale_2.data.detach().cpu().tolist()\n"
            "            return\n\n"
            "        if get_moe_a2a_backend().is_megamoe():\n"
        ),
    ),
    # 14f. ModelOptNvFp4FusedMoEMethod.create_moe_runner (ONLY inside ModelOptNvFp4FusedMoEMethod!)
    PatchEntry(
        name="modelopt_nvfp4_moe_create_runner_musa",
        rel_path="srt/layers/quantization/modelopt_quant.py",
        marker=(
            "    def create_moe_runner(\n"
            "        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig\n"
            "    ):\n"
            "        self.moe_runner_config = moe_runner_config\n"
            "        if self._use_musa_nvfp4:\n"
            "            self._moe_runner_backend = MoeRunnerBackend.TRITON\n"
            "            self.runner = None\n"
            "            return\n"
            "        moe_runner_backend = get_moe_runner_backend()\n\n"
            "        if moe_runner_backend.is_auto():\n"
        ),
        old=(
            "    def create_moe_runner(\n"
            "        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig\n"
            "    ):\n"
            "        self.moe_runner_config = moe_runner_config\n"
            "        moe_runner_backend = get_moe_runner_backend()\n\n"
            "        if moe_runner_backend.is_auto():\n"
        ),
        new=(
            "    def create_moe_runner(\n"
            "        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig\n"
            "    ):\n"
            "        self.moe_runner_config = moe_runner_config\n"
            "        if self._use_musa_nvfp4:\n"
            "            self._moe_runner_backend = MoeRunnerBackend.TRITON\n"
            "            self.runner = None\n"
            "            return\n"
            "        moe_runner_backend = get_moe_runner_backend()\n\n"
            "        if moe_runner_backend.is_auto():\n"
        ),
    ),
    # 14g. ModelOptNvFp4FusedMoEMethod._apply_musa_nvfp4 + apply dispatch
    PatchEntry(
        name="modelopt_nvfp4_moe_apply_musa",
        rel_path="srt/layers/quantization/modelopt_quant.py",
        marker="def _apply_musa_nvfp4(",
        old=(
            "    def apply(\n"
            "        self,\n"
            "        layer: FusedMoE,\n"
            "        dispatch_output: StandardDispatchOutput,\n"
            "    ) -> CombineInput:\n"
            "        if layer._mega_moe_nvfp4:\n"
            "            raise RuntimeError(\n"
            '                "NVFP4 MegaMoE experts cannot fall back to the fused MoE path; "\n'
            '                "the model block must route every forward through "\n'
            '                "run_mega_routed_experts (check the MegaMoE token budget)."\n'
            "            )\n"
        ),
        new=(
            "    def _apply_musa_nvfp4(\n"
            "        self,\n"
            "        layer: torch.nn.Module,\n"
            "        dispatch_output: StandardDispatchOutput,\n"
            "    ) -> CombineInput:\n"
            "        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput\n\n"
            "        x = dispatch_output.hidden_states\n"
            "        if x.numel() == 0 or x.shape[0] == 0:\n"
            "            return StandardCombineInput(hidden_states=torch.empty_like(x))\n\n"
            "        if x.dtype != torch.bfloat16 or not x.is_contiguous():\n"
            "            x = x.to(torch.bfloat16).contiguous()\n\n"
            "        topk_output = dispatch_output.topk_output\n"
            "        topk_ids = topk_output.topk_ids\n"
            "        topk_weights = topk_output.topk_weights\n"
            "        if topk_ids.dtype not in (torch.int32, torch.int64):\n"
            "            topk_ids = topk_ids.to(torch.int32)\n"
            "        if not topk_ids.is_contiguous():\n"
            "            topk_ids = topk_ids.contiguous()\n"
            "        if topk_weights.dtype not in (torch.float32, torch.bfloat16):\n"
            "            topk_weights = topk_weights.to(torch.float32)\n"
            "        if not topk_weights.is_contiguous():\n"
            "            topk_weights = topk_weights.contiguous()\n\n"
            "        if (\n"
            '            not getattr(layer, "should_fuse_routed_scaling_factor_in_topk", True)\n'
            '            and (getattr(layer, "routed_scaling_factor", 1.0) or 1.0) != 1.0\n'
            "        ):\n"
            "            topk_weights = (\n"
            "                topk_weights * float(layer.routed_scaling_factor)\n"
            "            ).contiguous()\n\n"
            "        M, H = int(x.shape[0]), int(x.shape[1])\n"
            "        I = int(layer.intermediate_size_per_partition)\n"
            "        topk = int(topk_ids.shape[1])\n"
            "        E = int(layer.w13_weight.shape[0])\n\n"
            "        w13_u8 = layer.w13_weight.data\n"
            "        s13_u8 = layer.w13_weight_scale.data\n"
            "        gs13_d = layer.w13_weight_scale_2.data\n"
            "        w2_u8 = layer.w2_weight.data\n"
            "        s2_u8 = layer.w2_weight_scale.data\n"
            "        gs2_d = layer.w2_weight_scale_2.data\n\n"
            "        lib = _get_musa_nvfp4_moe_lib()\n"
            "        cur_s = torch.musa.current_stream(x.device)\n"
            '        stream_ptr = int(getattr(cur_s, "musa_stream", getattr(cur_s, "cuda_stream", 0)))\n\n'
            '        max_gemv_m = int(os.environ.get("XTS_NVFP4_GEMV_MAX_M", "16"))\n'
            "        if M <= max_gemv_m:\n"
            "            buf_key = (x.device, I)\n"
            '            act_buf = _MUSA_NVFP4_MOE_STATE["act_buf"].get(buf_key)\n'
            "            need_rows = max(M * topk, max_gemv_m * topk)\n"
            "            if act_buf is None or act_buf.shape[0] < need_rows:\n"
            "                act_buf = torch.empty(\n"
            "                    (need_rows, I), dtype=torch.float32, device=x.device\n"
            "                )\n"
            '                _MUSA_NVFP4_MOE_STATE["act_buf"][buf_key] = act_buf\n'
            "            out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)\n"
            "            rc = lib.musa_nvfp4_moe_forward(\n"
            "                stream_ptr,\n"
            "                x.data_ptr(),\n"
            "                w13_u8.data_ptr(),\n"
            "                s13_u8.data_ptr(),\n"
            "                gs13_d.data_ptr(),\n"
            "                w2_u8.data_ptr(),\n"
            "                s2_u8.data_ptr(),\n"
            "                gs2_d.data_ptr(),\n"
            "                topk_ids.data_ptr(),\n"
            "                topk_weights.data_ptr(),\n"
            "                act_buf.data_ptr(),\n"
            "                out.data_ptr(),\n"
            "                M,\n"
            "                H,\n"
            "                I,\n"
            "                topk,\n"
            "                1 if topk_ids.dtype == torch.int64 else 0,\n"
            "                1 if topk_weights.dtype == torch.bfloat16 else 0,\n"
            "            )\n"
            "            if rc != 0:\n"
            '                raise RuntimeError(f"musa_nvfp4_moe_forward failed rc={rc}")\n'
            "            return StandardCombineInput(hidden_states=out)\n\n"
            "        # Prefill / batched path (M > max_gemv_m): dequant active experts to BF16 + torch.mm\n"
            "        sc_key = (x.device, H, I)\n"
            '        w13_bf16 = _MUSA_NVFP4_MOE_STATE["w13_scratch"].get(sc_key)\n'
            "        if w13_bf16 is None:\n"
            "            w13_bf16 = torch.empty((2 * I, H), dtype=torch.bfloat16, device=x.device)\n"
            '            _MUSA_NVFP4_MOE_STATE["w13_scratch"][sc_key] = w13_bf16\n'
            '        w2_bf16 = _MUSA_NVFP4_MOE_STATE["w2_scratch"].get(sc_key)\n'
            "        if w2_bf16 is None:\n"
            "            w2_bf16 = torch.empty((H, I), dtype=torch.bfloat16, device=x.device)\n"
            '            _MUSA_NVFP4_MOE_STATE["w2_scratch"][sc_key] = w2_bf16\n\n'
            '        gs13_list = getattr(layer, "_musa_gs13_list", None)\n'
            "        if gs13_list is None:\n"
            "            gs13_list = gs13_d.detach().cpu().tolist()\n"
            "            layer._musa_gs13_list = gs13_list\n"
            '        gs2_list = getattr(layer, "_musa_gs2_list", None)\n'
            "        if gs2_list is None:\n"
            "            gs2_list = gs2_d.detach().cpu().tolist()\n"
            "            layer._musa_gs2_list = gs2_list\n\n"
            "        out = torch.zeros((M, H), dtype=torch.bfloat16, device=x.device)\n"
            "        flat_ids = topk_ids.reshape(-1)\n"
            "        flat_wts = topk_weights.reshape(-1)\n"
            "        order = torch.argsort(flat_ids, stable=False)\n"
            "        sorted_ids = flat_ids[order]\n"
            "        uniq_e, counts = torch.unique_consecutive(sorted_ids, return_counts=True)\n"
            '        tok_order = torch.div(order, topk, rounding_mode="floor")\n'
            "        wt_sorted = flat_wts[order]\n\n"
            "        off = 0\n"
            "        for e, cnt in zip(uniq_e.tolist(), counts.tolist()):\n"
            "            slot_tok = tok_order[off : off + cnt]\n"
            "            slot_wt = wt_sorted[off : off + cnt]\n"
            "            off += cnt\n"
            "            if e < 0 or e >= E or cnt == 0:\n"
            "                continue\n\n"
            "            rc1 = lib.musa_nvfp4_dequant_mat(\n"
            "                stream_ptr,\n"
            "                w13_u8[e, :I].data_ptr(),\n"
            "                s13_u8[e, :I].data_ptr(),\n"
            "                float(gs13_list[e][0]),\n"
            "                w13_bf16[:I].data_ptr(),\n"
            "                I,\n"
            "                H,\n"
            "            )\n"
            "            rc2 = lib.musa_nvfp4_dequant_mat(\n"
            "                stream_ptr,\n"
            "                w13_u8[e, I:].data_ptr(),\n"
            "                s13_u8[e, I:].data_ptr(),\n"
            "                float(gs13_list[e][1]),\n"
            "                w13_bf16[I:].data_ptr(),\n"
            "                I,\n"
            "                H,\n"
            "            )\n"
            "            rc3 = lib.musa_nvfp4_dequant_mat(\n"
            "                stream_ptr,\n"
            "                w2_u8[e].data_ptr(),\n"
            "                s2_u8[e].data_ptr(),\n"
            "                float(gs2_list[e]),\n"
            "                w2_bf16.data_ptr(),\n"
            "                H,\n"
            "                I,\n"
            "            )\n"
            "            if rc1 != 0 or rc2 != 0 or rc3 != 0:\n"
            "                raise RuntimeError(\n"
            '                    f"musa_nvfp4_dequant_mat failed rc=({rc1}, {rc2}, {rc3})"\n'
            "                )\n\n"
            "            x_e = x[slot_tok]\n"
            "            gu = torch.mm(x_e, w13_bf16.t())\n"
            "            act = F.silu(gu[:, :I]) * gu[:, I:]\n"
            "            y_e = torch.mm(act, w2_bf16.t()) * slot_wt.unsqueeze(-1).to(torch.bfloat16)\n"
            "            out.index_add_(0, slot_tok, y_e)\n\n"
            "        return StandardCombineInput(hidden_states=out)\n\n"
            "    def apply(\n"
            "        self,\n"
            "        layer: FusedMoE,\n"
            "        dispatch_output: StandardDispatchOutput,\n"
            "    ) -> CombineInput:\n"
            '        if getattr(layer, "_mega_moe_nvfp4", False):\n'
            "            raise RuntimeError(\n"
            '                "NVFP4 MegaMoE experts cannot fall back to the fused MoE path; "\n'
            '                "the model block must route every forward through "\n'
            '                "run_mega_routed_experts (check the MegaMoE token budget)."\n'
            "            )\n"
            "        if self._use_musa_nvfp4:\n"
            "            activation = self.moe_runner_config.activation\n"
            '            if activation != "silu" or not layer.moe_runner_config.is_gated:\n'
            "                raise ValueError(\n"
            '                    f"MUSA NVFP4 MoE currently supports gated SiLU only, got {activation=}, is_gated={layer.moe_runner_config.is_gated}"\n'
            "                )\n"
            "            return self._apply_musa_nvfp4(layer, dispatch_output)\n"
        ),
    ),
    # 15. encode_receiver.py: pass model_name=server_args.model_path when loading processor
    PatchEntry(
        name="encode_receiver_model_name",
        rel_path="srt/disaggregation/encode_receiver.py",
        marker="model_name=server_args.model_path,",
        old=(
            "        try:\n"
            "            _processor = get_processor(\n"
            "                server_args.tokenizer_path,\n"
            "                tokenizer_mode=server_args.tokenizer_mode,\n"
            "                trust_remote_code=server_args.trust_remote_code,\n"
            "                revision=server_args.revision,\n"
            "                use_fast=not server_args.disable_fast_image_processor,\n"
            "                **extra_kwargs,\n"
            "            )\n"
            "        except ValueError as e:\n"
            "            error_message = str(e)\n"
            '            if "does not have a slow version" in error_message:\n'
            "                logger.info(\n"
            '                    f"Processor {server_args.tokenizer_path} does not have a slow version. Automatically use fast version"\n'
            "                )\n"
            "                _processor = get_processor(\n"
            "                    server_args.tokenizer_path,\n"
            "                    tokenizer_mode=server_args.tokenizer_mode,\n"
            "                    trust_remote_code=server_args.trust_remote_code,\n"
            "                    revision=server_args.revision,\n"
            "                    use_fast=True,\n"
            "                    **extra_kwargs,\n"
            "                )\n"
        ),
        new=(
            "        try:\n"
            "            _processor = get_processor(\n"
            "                server_args.tokenizer_path,\n"
            "                tokenizer_mode=server_args.tokenizer_mode,\n"
            "                trust_remote_code=server_args.trust_remote_code,\n"
            "                revision=server_args.revision,\n"
            "                use_fast=not server_args.disable_fast_image_processor,\n"
            "                model_name=server_args.model_path,\n"
            "                **extra_kwargs,\n"
            "            )\n"
            "        except ValueError as e:\n"
            "            error_message = str(e)\n"
            '            if "does not have a slow version" in error_message:\n'
            "                logger.info(\n"
            '                    f"Processor {server_args.tokenizer_path} does not have a slow version. Automatically use fast version"\n'
            "                )\n"
            "                _processor = get_processor(\n"
            "                    server_args.tokenizer_path,\n"
            "                    tokenizer_mode=server_args.tokenizer_mode,\n"
            "                    trust_remote_code=server_args.trust_remote_code,\n"
            "                    revision=server_args.revision,\n"
            "                    use_fast=True,\n"
            "                    model_name=server_args.model_path,\n"
            "                    **extra_kwargs,\n"
            "                )\n"
        ),
    ),
    # 16. qwen3_vl.py: skip constructing visual tower when language_only=True
    PatchEntry(
        name="qwen3_vl_skip_visual_language_only",
        rel_path="srt/models/qwen3_vl.py",
        marker="self.visual = None  # language_only",
        old=(
            "        self.visual = Qwen3VLMoeVisionModel(\n"
            "            config.vision_config,\n"
            "            # NOTE: Qwen3-VL vision encoder currently supports BitsAndBytes 4-bit quantization.\n"
            "            # Other quantization methods (e.g., GPTQ, AWQ) are untested and may not be supported.\n"
            "            quant_config=None,\n"
            '            norm_eps=getattr(config, "rms_norm_eps", 1e-6),\n'
            '            prefix=add_prefix("model.visual", prefix),\n'
            "            use_data_parallel=self.use_data_parallel,\n"
            "        )\n"
        ),
        new=(
            '        if getattr(config, "language_only", False):\n'
            "            self.visual = None  # language_only\n"
            "        else:\n"
            "            self.visual = Qwen3VLMoeVisionModel(\n"
            "                config.vision_config,\n"
            "                # NOTE: Qwen3-VL vision encoder currently supports BitsAndBytes 4-bit quantization.\n"
            "                # Other quantization methods (e.g., GPTQ, AWQ) are untested and may not be supported.\n"
            "                quant_config=None,\n"
            '                norm_eps=getattr(config, "rms_norm_eps", 1e-6),\n'
            '                prefix=add_prefix("model.visual", prefix),\n'
            "                use_data_parallel=self.use_data_parallel,\n"
            "            )\n"
        ),
    ),
    # 17. kv_cache_configurator.py: pass PLE side-state kwargs in _build_hybrid_req_pool
    PatchEntry(
        name="kv_cache_configurator_hybrid_req_pool_ple",
        rel_path="srt/mem_cache/kv_cache_configurator.py",
        marker="# QFNMX_HYBRID_REQ_PLE:",
        old=(
            "            enable_gdn_replayssm_spec=(\n"
            "                self.server_args.enable_gdn_replayssm_spec\n"
            "                and self.hybrid_gdn_config is not None\n"
            "            ),\n"
            "        )\n"
            "        return req_to_token_pool\n"
        ),
        new=(
            "            enable_gdn_replayssm_spec=(\n"
            "                self.server_args.enable_gdn_replayssm_spec\n"
            "                and self.hybrid_gdn_config is not None\n"
            "            ),\n"
            "            # QFNMX_HYBRID_REQ_PLE: wire PLE short-conv & n-gram pools on main hybrid pool\n"
            "            **self._qfnmx_ple_pool_kwargs(),\n"
            '            ple_ngram_size=_qfnmx_hf_get(self.model_config, "ngram_size"),\n'
            '            ple_ngram_eos_token_id=_qfnmx_hf_get(self.model_config, "eos_token_id"),\n'
            "        )\n"
            "        return req_to_token_pool\n"
        ),
    ),
    # 18a. Remove stray QFNMX_DBG_ARGS pasted inside @triton.jit def fused_moe_kernel
    PatchEntry(
        name="fused_moe_triton_kernels_clean_dbg",
        rel_path="kernels/ops/moe/fused_moe_triton_kernels.py",
        marker="XTS_S5000_CLEAN_FUSED_MOE_KERNEL",
        old=(
            "    # ===== END TO BE REFACTORED ====\n"
            "    # QFNMX_DBG_ARGS: 排查 mxfp4 数值\n"
            '    if not globals().get("_qfnmx_dbg_done"):\n'
            '        globals()["_qfnmx_dbg_done"] = True\n'
            "        try:\n"
            "            print(\n"
            '                "[QFNMX_DBG_ARGS2] flag=%s " % _MXFP4_W4A16 + \n'
            '                f"A={A.dtype} B={B.dtype} B_scale={None if B_scale is None else B_scale.dtype} "\n'
            '                f"B_scale_shape={None if B_scale is None else tuple(B_scale.shape)} "\n'
            '                f"B_shape={tuple(B.shape)} block_shape={block_shape} "\n'
            '                f"use_int4_w4a16={use_int4_w4a16}",\n'
            "                flush=True,\n"
            "            )\n"
            "            if B_scale is not None:\n"
            "                bs = B_scale\n"
            "                print(\n"
            '                    f"[QFNMX_DBG_ARGS] B_scale min={bs.min().item()} max={bs.max().item()} "\n'
            '                    f"mean={bs.float().mean().item():.4f}",\n'
            "                    flush=True,\n"
            "                )\n"
            "            print(\n"
            '                f"[QFNMX_DBG_ARGS] B min={B.min().item()} max={B.max().item()}",\n'
            "                flush=True,\n"
            "            )\n"
            "        except Exception as e:  # pragma: no cover\n"
            '            print(f"[QFNMX_DBG_ARGS] failed: {e}", flush=True)\n'
            "    elif FUSE_SUM_ALL_REDUCE:\n"
        ),
        new=(
            "    # ===== END TO BE REFACTORED ====\n"
            "    # XTS_S5000_CLEAN_FUSED_MOE_KERNEL: removed stray Python debug block inside @triton.jit\n"
            "    elif FUSE_SUM_ALL_REDUCE:\n"
        ),
    ),
    # 18b. Enforce num_stages=1 on MUSA FP8 MoE & gate [QFNMX_MOE_CFG] log behind env var
    PatchEntry(
        name="fused_moe_triton_kernels_fp8_stages",
        rel_path="kernels/ops/moe/fused_moe_triton_kernels.py",
        marker="XTS_S5000_MOE_FP8_STAGES1",
        old=(
            "    if _qk not in _QFNMX_MOE_CFG_SEEN:\n"
            "        _QFNMX_MOE_CFG_SEEN.add(_qk)\n"
            "        print(\n"
            '            "[QFNMX_MOE_CFG] M=%d N=%d K=%d E=%d topk=%d cfg=%s"\n'
            '            % (A.shape[0], B.shape[2] - padded_size, A.shape[1], B.shape[0], top_k,\n'
            "               dict(config)),\n"
            "            flush=True,\n"
            "        )\n"
        ),
        new=(
            "    # XTS_S5000_MOE_FP8_STAGES1: prevent MUSA Triton FP8 tl.dot page-boundary IMA + gate log spam\n"
            '    if _is_musa and use_fp8_w8a8 and int(config.get("num_stages", 1)) >= 2:\n'
            '        config = {**config, "num_stages": 1}\n'
            '    if _qk not in _QFNMX_MOE_CFG_SEEN and os.environ.get("QFNMX_MOE_CFG_LOG", "0") == "1":\n'
            "        _QFNMX_MOE_CFG_SEEN.add(_qk)\n"
            "        print(\n"
            '            "[QFNMX_MOE_CFG] M=%d N=%d K=%d E=%d topk=%d cfg=%s"\n'
            '            % (A.shape[0], B.shape[2] - padded_size, A.shape[1], B.shape[0], top_k,\n'
            "               dict(config)),\n"
            "            flush=True,\n"
            "        )\n"
        ),
    ),
    # 19. Tighten fp8_utils.py triton_scaled_mm num_stages=1 on MUSA
    PatchEntry(
        name="fp8_utils_musa_num_stages_1",
        rel_path="srt/layers/quantization/fp8_utils.py",
        marker="num_stages=1 if _is_musa else 3,",
        old="        num_stages=2 if _is_musa else 3,\n",
        new="        num_stages=1 if _is_musa else 3,\n",
    ),
    # 20a. Generalize HyperConnection fused mix kernel to Qwen4 (hs=2048, L=256, M<=16)
    PatchEntry(
        name="hyperconnection_generalize_mix",
        rel_path="srt/layers/hyperconnection.py",
        marker="XTS_S5000_HC_MIX_GEN",
        old=(
            '        if self._hcf_enabled and torch.musa.is_available():\n'
            '            self._hcf_lib = _qfnmx_hc_fused_ensure_lib()\n'
            '            if self._hcf_lib is not None:\n'
            '                self._hcf_buf = torch.empty(\n'
            '                    8 * 320,\n'
            '                    dtype=torch.float32,\n'
            '                    device=torch.device("musa", torch.musa.current_device()),\n'
            '                )\n\n'
            '        def _mix_compute(\n'
            '            hyper_input_normed: torch.Tensor,\n'
            '            input_mix_weight_down: torch.Tensor,\n'
            '            input_mix_weight_up: torch.Tensor,\n'
            '            hc: int,\n'
            '            hs: int,\n'
            '        ) -> torch.Tensor:\n'
            '            _hcf_lib = self._hcf_lib\n'
            '            _hcf_buf = self._hcf_buf\n'
            '            if (\n'
            '                _hcf_lib is not None\n'
            '                and _hcf_buf is not None\n'
            '                and hc == 4\n'
            '                and hs == 2560\n'
            '                and hyper_input_normed.dim() == 2\n'
            '                and 1 <= hyper_input_normed.shape[0] <= self._hcf_read_maxm\n'
            '                and hyper_input_normed.shape[1] == 10240\n'
            '                and input_mix_weight_down.shape == (320, 10240)\n'
            '                and input_mix_weight_up.shape == (10240, 320)\n'
            '                and hyper_input_normed.is_cuda\n'
            '                and hyper_input_normed.device == _hcf_buf.device\n'
            '                and hyper_input_normed.dtype is torch.bfloat16\n'
            '                and input_mix_weight_down.dtype is torch.bfloat16\n'
            '                and input_mix_weight_up.dtype is torch.bfloat16\n'
            '                and hyper_input_normed.is_contiguous()\n'
            '                and input_mix_weight_down.is_contiguous()\n'
            '                and input_mix_weight_up.is_contiguous()\n'
            '            ):\n'
            '                _m_hcf = hyper_input_normed.shape[0]\n'
            '                _out_hcf = torch.empty((_m_hcf, hs), dtype=torch.bfloat16, device=hyper_input_normed.device)\n'
            '                if (\n'
            '                    _hcf_lib.mp31_hc_mix_fused_run(\n'
            '                        torch.musa.current_stream().musa_stream,\n'
            '                        hyper_input_normed.data_ptr(),\n'
            '                        input_mix_weight_down.data_ptr(),\n'
            '                        input_mix_weight_up.data_ptr(),\n'
            '                        _hcf_buf.data_ptr(),\n'
            '                        _out_hcf.data_ptr(),\n'
            '                        _m_hcf,\n'
            '                        hs,\n'
            '                        320,\n'
            '                        hc,\n'
            '                    ) == 0\n'
            '                ):\n'
            '                    return _out_hcf\n'
        ),
        new=(
            '        # XTS_S5000_HC_MIX_GEN: generalize buffer and shape guards for hs=2048/2560 and M<=16\n'
            '        if self._hcf_enabled and torch.musa.is_available():\n'
            '            self._hcf_lib = _qfnmx_hc_fused_ensure_lib()\n'
            '            if self._hcf_lib is not None:\n'
            '                self._hcf_buf = torch.empty(\n'
            '                    16 * 512,\n'
            '                    dtype=torch.float32,\n'
            '                    device=torch.device("musa", torch.musa.current_device()),\n'
            '                )\n\n'
            '        def _mix_compute(\n'
            '            hyper_input_normed: torch.Tensor,\n'
            '            input_mix_weight_down: torch.Tensor,\n'
            '            input_mix_weight_up: torch.Tensor,\n'
            '            hc: int,\n'
            '            hs: int,\n'
            '        ) -> torch.Tensor:\n'
            '            _hcf_lib = self._hcf_lib\n'
            '            _hcf_buf = self._hcf_buf\n'
            '            _k_hcf = hc * hs\n'
            '            _l_hcf = int(input_mix_weight_down.shape[0]) if input_mix_weight_down.dim() == 2 else 0\n'
            '            if (\n'
            '                _hcf_lib is not None\n'
            '                and _hcf_buf is not None\n'
            '                and hc == 4\n'
            '                and hs in (2048, 2560)\n'
            '                and _l_hcf in (256, 320)\n'
            '                and hyper_input_normed.dim() == 2\n'
            '                and 1 <= hyper_input_normed.shape[0] <= min(self._hcf_read_maxm, 16)\n'
            '                and hyper_input_normed.shape[1] == _k_hcf\n'
            '                and input_mix_weight_down.shape == (_l_hcf, _k_hcf)\n'
            '                and input_mix_weight_up.shape == (_k_hcf, _l_hcf)\n'
            '                and hyper_input_normed.is_cuda\n'
            '                and hyper_input_normed.device == _hcf_buf.device\n'
            '                and hyper_input_normed.dtype is torch.bfloat16\n'
            '                and input_mix_weight_down.dtype is torch.bfloat16\n'
            '                and input_mix_weight_up.dtype is torch.bfloat16\n'
            '                and hyper_input_normed.is_contiguous()\n'
            '                and input_mix_weight_down.is_contiguous()\n'
            '                and input_mix_weight_up.is_contiguous()\n'
            '            ):\n'
            '                _m_hcf = hyper_input_normed.shape[0]\n'
            '                _out_hcf = torch.empty((_m_hcf, hs), dtype=torch.bfloat16, device=hyper_input_normed.device)\n'
            '                if (\n'
            '                    _hcf_lib.mp31_hc_mix_fused_run(\n'
            '                        torch.musa.current_stream().musa_stream,\n'
            '                        hyper_input_normed.data_ptr(),\n'
            '                        input_mix_weight_down.data_ptr(),\n'
            '                        input_mix_weight_up.data_ptr(),\n'
            '                        _hcf_buf.data_ptr(),\n'
            '                        _out_hcf.data_ptr(),\n'
            '                        _m_hcf,\n'
            '                        hs,\n'
            '                        _l_hcf,\n'
            '                        hc,\n'
            '                    ) == 0\n'
            '                ):\n'
            '                    return _out_hcf\n'
        ),
    ),
    # 20b. Generalize HyperConnection fused inject_combine kernel to Qwen4 (hs=2048, M<=16)
    PatchEntry(
        name="hyperconnection_generalize_combine",
        rel_path="srt/layers/hyperconnection.py",
        marker="XTS_S5000_HC_COMB_GEN",
        old=(
            '            _hcf_lib = self._hcf_lib\n'
            '            if (\n'
            '                _hcf_lib is not None\n'
            '                and hc == 4\n'
            '                and hs == 2560\n'
            '                and block_output.dim() == 2\n'
            '                and residual.dim() == 2\n'
            '                and normed_residual.dim() == 2\n'
            '                and 1 <= residual.shape[0] <= self._hcf_comb_maxm\n'
            '                and block_output.shape == (residual.shape[0], 2560)\n'
            '                and residual.shape == (residual.shape[0], 10240)\n'
            '                and normed_residual.shape == (residual.shape[0], 10240)\n'
            '                and block_inject_weight.shape == (4, 10240)\n'
            '                and block_output.is_cuda\n'
            '                and residual.is_cuda\n'
            '                and normed_residual.is_cuda\n'
            '                and block_output.dtype is torch.bfloat16\n'
            '                and residual.dtype is torch.bfloat16\n'
            '                and normed_residual.dtype is torch.bfloat16\n'
            '                and block_inject_weight.dtype is torch.bfloat16\n'
            '                and block_output.is_contiguous()\n'
            '                and residual.is_contiguous()\n'
            '                and normed_residual.is_contiguous()\n'
            '                and block_inject_weight.is_contiguous()\n'
            '            ):\n'
            '                _m_hcf = residual.shape[0]\n'
            '                _out_hcf = torch.empty((_m_hcf, 10240), dtype=torch.bfloat16, device=residual.device)\n'
        ),
        new=(
            '            # XTS_S5000_HC_COMB_GEN\n'
            '            _hcf_lib = self._hcf_lib\n'
            '            _k_hcf = hc * hs\n'
            '            if (\n'
            '                _hcf_lib is not None\n'
            '                and hc == 4\n'
            '                and hs in (2048, 2560)\n'
            '                and block_output.dim() == 2\n'
            '                and residual.dim() == 2\n'
            '                and normed_residual.dim() == 2\n'
            '                and 1 <= residual.shape[0] <= min(self._hcf_comb_maxm, 16)\n'
            '                and block_output.shape == (residual.shape[0], hs)\n'
            '                and residual.shape == (residual.shape[0], _k_hcf)\n'
            '                and normed_residual.shape == (residual.shape[0], _k_hcf)\n'
            '                and block_inject_weight.shape == (hc, _k_hcf)\n'
            '                and block_output.is_cuda\n'
            '                and residual.is_cuda\n'
            '                and normed_residual.is_cuda\n'
            '                and block_output.dtype is torch.bfloat16\n'
            '                and residual.dtype is torch.bfloat16\n'
            '                and normed_residual.dtype is torch.bfloat16\n'
            '                and block_inject_weight.dtype is torch.bfloat16\n'
            '                and block_output.is_contiguous()\n'
            '                and residual.is_contiguous()\n'
            '                and normed_residual.is_contiguous()\n'
            '                and block_inject_weight.is_contiguous()\n'
            '            ):\n'
            '                _m_hcf = residual.shape[0]\n'
            '                _out_hcf = torch.empty((_m_hcf, _k_hcf), dtype=torch.bfloat16, device=residual.device)\n'
        ),
    ),
    # 21. Allow shared_expert.down_proj [2048, 512] in mp31_bf16_gemv without catching o_proj [2048, 4096]
    PatchEntry(
        name="unquant_bf16_gemv_shared_down_proj",
        rel_path="srt/layers/quantization/unquant.py",
        marker="XTS_S5000_BF16_GEMV_DOWN_PROJ",
        old=(
            '                _maxm_bg = (\n'
            '                    8\n'
            '                    if _n_bg <= 128\n'
            '                    else (_st_bg["maxm"] if _n_bg <= _st_bg["maxn"] else 0)\n'
            '                )\n'
        ),
        new=(
            '                # XTS_S5000_BF16_GEMV_DOWN_PROJ: route [2048, 512] without trapping o_proj [2048, 4096]\n'
            '                _maxm_bg = (\n'
            '                    8\n'
            '                    if _n_bg <= 128\n'
            '                    else (\n'
            '                        _st_bg["maxm"]\n'
            '                        if (_n_bg <= _st_bg["maxn"] or (_k_bg <= 512 and _n_bg <= 2048))\n'
            '                        else 0\n'
            '                    )\n'
            '                )\n'
        ),
    ),
    # 22a. Set default NVFP4 small-M GEMV crossover to M <= 32
    PatchEntry(
        name="modelopt_nvfp4_s5000_maxm32",
        rel_path="srt/layers/quantization/modelopt_quant.py",
        marker='int(os.environ.get("XTS_NVFP4_GEMV_MAX_M", "32"))',
        old='        max_gemv_m = int(os.environ.get("XTS_NVFP4_GEMV_MAX_M", "16"))\n',
        new='        max_gemv_m = int(os.environ.get("XTS_NVFP4_GEMV_MAX_M", "32"))\n',
    ),
    # 22b. Route M > max_gemv_m NVFP4 MoE to zero-sync active-expert BF16 dequant + Triton fused_experts
    PatchEntry(
        name="modelopt_nvfp4_s5000_large_m",
        rel_path="srt/layers/quantization/modelopt_quant.py",
        marker="XTS_S5000_NVFP4_LARGE_M",
        old=(
            '        # Prefill / batched path (M > max_gemv_m): dequant active experts to BF16 + torch.mm\n'
            '        sc_key = (x.device, H, I)\n'
        ),
        new=(
            '        # XTS_S5000_NVFP4_LARGE_M: zero-sync active-expert BF16 dequant + Triton fused_experts\n'
            '        if os.environ.get("XTS_QWEN4_S5000_OPT", "0") == "1":\n'
            '            from sglang.srt.layers.s5000_qwen4_opt import musa_nvfp4_large_m_forward\n\n'
            '            out = musa_nvfp4_large_m_forward(\n'
            '                x,\n'
            '                w13_u8,\n'
            '                s13_u8,\n'
            '                gs13_d,\n'
            '                w2_u8,\n'
            '                s2_u8,\n'
            '                gs2_d,\n'
            '                topk_ids,\n'
            '                topk_weights,\n'
            '                layer,\n'
            '                router_logits=getattr(topk_output, "router_logits", None),\n'
            '            )\n'
            '            return StandardCombineInput(hidden_states=out)\n\n'
            '        # Prefill / batched path (M > max_gemv_m): dequant active experts to BF16 + torch.mm\n'
            '        sc_key = (x.device, H, I)\n'
        ),
    ),
    # 23. One-shot Rowwise FP8 lm_head & shared MoE scratch pre-alloc on Qwen4 target load
    PatchEntry(
        name="qwen4_exp_s5000_target_opt_hook",
        rel_path="srt/models/qwen4_exp.py",
        marker="XTS_S5000_TARGET_OPT_HOOK",
        old=(
            "        self._qfnmx_maybe_quantize_lm_head_fp8()\n"
            "        self._qfnmx_maybe_quantize_shared_expert_fp8()\n"
            "        self._maybe_quantize_lm_head()\n"
            "        self._qfnmx_maybe_gc_tune()\n"
        ),
        new=(
            "        self._qfnmx_maybe_quantize_lm_head_fp8()\n"
            "        self._qfnmx_maybe_quantize_shared_expert_fp8()\n"
            "        self._maybe_quantize_lm_head()\n"
            "        self._qfnmx_maybe_gc_tune()\n"
            "        # XTS_S5000_TARGET_OPT_HOOK\n"
            "        import os as _os_s5\n\n"
            '        if _os_s5.environ.get("XTS_QWEN4_S5000_OPT", "0") == "1":\n'
            "            from sglang.srt.layers.s5000_qwen4_opt import quantize_qwen4_target_s5000\n\n"
            "            quantize_qwen4_target_s5000(self)\n"
        ),
    ),
    # 24. One-shot BF16 -> NVFP4 MTP expert quantization on Qwen4 MTP load
    PatchEntry(
        name="qwen4_exp_mtp_s5000_opt_hook",
        rel_path="srt/models/qwen4_exp_mtp.py",
        marker="XTS_S5000_MTP_OPT_HOOK",
        old=(
            '                    "Quantized %d draft (MTP) shared-expert projections to "\n'
            '                    "FP8 e4m3 with 128x128 block scales",\n'
            "                    n,\n"
            "                )\n"
            "        return loaded\n"
        ),
        new=(
            '                    "Quantized %d draft (MTP) shared-expert projections to "\n'
            '                    "FP8 e4m3 with 128x128 block scales",\n'
            "                    n,\n"
            "                )\n"
            "        # XTS_S5000_MTP_OPT_HOOK\n"
            "        import os as _os_s5_mtp\n\n"
            '        if _os_s5_mtp.environ.get("XTS_QWEN4_S5000_OPT", "0") == "1":\n'
            "            from sglang.srt.layers.s5000_qwen4_opt import quantize_qwen4_mtp_s5000\n\n"
            "            quantize_qwen4_mtp_s5000(self)\n"
            "        return loaded\n"
        ),
    ),
    # 20c. Remove dead hc_fused_musa import fallback in GroupedGemmaRMSNorm.forward
    PatchEntry(
        name="hyperconnection_clean_dead_hc_fused_norm",
        rel_path="srt/layers/hyperconnection.py",
        marker="XTS_S5000_CLEAN_HC_NORM_FALLBACK",
        old=(
            '        import os as _os\n'
            '        if (\n'
            '            _os.environ.get("QFNMX_HC_FUSED") == "1"\n'
            '            and self.group_size is not None\n'
            '            and x.dim() == 2\n'
            '            and x.shape[-1] % self.group_size == 0\n'
            '            and x.dtype == torch.bfloat16\n'
            '        ):\n'
            '            try:\n'
            '                from sglang.kernels.ops.layernorm.hc_fused_musa import (\n'
            '                    grouped_rmsnorm_musa,\n'
            '                )\n'
            '                return grouped_rmsnorm_musa(\n'
            '                    x, self.weight, x.shape[-1] // self.group_size,\n'
            '                    self.variance_epsilon,\n'
            '                )\n'
            '            except Exception as _e:\n'
            '                print(f"[QFNMX] fused norm fallback: {_e}", flush=True)\n'
        ),
        new=(
            '        import os as _os  # XTS_S5000_CLEAN_HC_NORM_FALLBACK: go straight to grouped_gemma_rmsnorm (_qfnmx_ggn_triton)\n'
        ),
    ),
    # 20d. Remove dead hc_fused_musa import fallback in GatedResidual.combine
    PatchEntry(
        name="hyperconnection_clean_dead_hc_fused_combine",
        rel_path="srt/layers/hyperconnection.py",
        marker="XTS_S5000_CLEAN_HC_COMB_FALLBACK",
        old=(
            '        import os as _os\n'
            '        if (\n'
            '            _os.environ.get("QFNMX_HC_FUSED") == "1"\n'
            '            and partials is None\n'
            '            and hyper_input_normed is not None\n'
            '            and block_output.dtype == torch.bfloat16\n'
            '            and hyper_input.dtype == torch.bfloat16\n'
            '        ):\n'
            '            try:\n'
            '                from sglang.kernels.ops.layernorm.hc_fused_musa import (\n'
            '                    hc_combine_inject_musa,\n'
            '                )\n'
            '                return hc_combine_inject_musa(\n'
            '                    block_output, hyper_input,\n'
            '                    self.block_inject_weight.weight, hyper_input_normed,\n'
            '                    self.hc_count,\n'
            '                )\n'
            '            except Exception as _e:\n'
            '                print(f"[QFNMX] fused combine fallback: {_e}", flush=True)\n'
        ),
        new=(
            '        # XTS_S5000_CLEAN_HC_COMB_FALLBACK: combine handled by _combine_compute (mp31_hc_inject_combine_run)\n'
        ),
    ),
    # 25a. Allow fp8_e5m2 alongside fp8_e4m3fn in QSA chunk-prefill/pack/fused-pool checks on MP31
    PatchEntry(
        name="qsa_mp31_fp8_e5m2_widen",
        rel_path="srt/layers/attention/qwen_sparse_attn_backend.py",
        marker="XTS_S5000_QSA_FP8_E5M2_WIDEN",
        old=(
            "        if rows.dtype == dtype or rows.dtype == torch.float8_e4m3fn:\n"
            "            return rows\n"
        ),
        new=(
            "        # XTS_S5000_QSA_FP8_E5M2_WIDEN\n"
            "        if rows.dtype == dtype or rows.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):\n"
            "            return rows\n"
        ),
    ),
    PatchEntry(
        name="qsa_mp31_fp8_e5m2_pool",
        rel_path="srt/layers/attention/qwen_sparse_attn_backend.py",
        marker="XTS_S5000_QSA_FP8_E5M2_POOL",
        old=(
            "            and not storage.is_quantized_kv_cache\n"
            "            and storage.dtype in (torch.bfloat16, torch.float8_e4m3fn)\n"
        ),
        new=(
            "            and not storage.is_quantized_kv_cache\n"
            "            # XTS_S5000_QSA_FP8_E5M2_POOL\n"
            "            and storage.dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2)\n"
        ),
    ),
    PatchEntry(
        name="qsa_mp31_fp8_e5m2_pack",
        rel_path="srt/layers/attention/qwen_sparse_attn_backend.py",
        marker="XTS_S5000_QSA_FP8_E5M2_PACK",
        old=(
            "                max_k=max(sequence_lens, default=1),\n"
            "                output_dtype=None if k_buffer.dtype == torch.float8_e4m3fn else q.dtype,\n"
        ),
        new=(
            "                max_k=max(sequence_lens, default=1),\n"
            "                # XTS_S5000_QSA_FP8_E5M2_PACK\n"
            "                output_dtype=None if k_buffer.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else q.dtype,\n"
        ),
    ),
    # 25b. Direct Paged Sparse GQA Decode on MP31 (BF16, fp8_e4m3, fp8_e5m2 KV pools)
    PatchEntry(
        name="qsa_mp31_direct_paged_decode",
        rel_path="srt/layers/attention/qwen_sparse_attn_backend.py",
        marker="XTS_S5000_QSA_PAGED_DECODE",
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
            "                gathered_rows=quantized,\n"
            "            )\n\n"
            "        # QFNMX_QSA_FAST：rows=1、非量化、bf16 时走自研 split-K 稀疏注意力\n"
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
            "                gathered_rows=quantized,\n"
            "            )\n"
            "        # XTS_S5000_QSA_PAGED_DECODE\n"
            "        import os as _os_mp31\n\n"
            "        if (\n"
            "            not quantized\n"
            '            and _os_mp31.environ.get("XTS_QWEN4_S5000_OPT", "0") == "1"\n'
            '            and _os_mp31.environ.get("XTS_S5000_QSA_PAGED", "1") == "1"\n'
            "            and q.dtype == torch.bfloat16\n"
            "            and q.ndim == 3\n"
            "            and q.shape[1] == 16\n"
            "            and q.shape[2] == 256\n"
            "            and k_buffer.ndim == 3\n"
            "            and k_buffer.shape[1] == 2\n"
            "            and k_buffer.shape[2] == 256\n"
            "            and k_buffer.dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2)\n"
            "        ):\n"
            "            req_indices = (\n"
            "                metadata.row_req_pool_indices\n"
            "                if metadata.row_req_pool_indices is not None\n"
            "                else forward_batch.req_pool_indices\n"
            "            )\n"
            "            if req_indices.numel() == q.shape[0] and metadata.sequence_lengths.numel() == q.shape[0]:\n"
            "                from sglang.srt.layers.s5000_qwen4_opt import mp31_qsa_paged_sparse_decode\n\n"
            "                return mp31_qsa_paged_sparse_decode(\n"
            "                    q,\n"
            "                    k_buffer,\n"
            "                    v_buffer,\n"
            "                    self.req_to_token_pool.req_to_token,\n"
            "                    req_indices,\n"
            "                    topk_indices,\n"
            "                    metadata.sequence_lengths,\n"
            "                    layer.scaling,\n"
            "                )\n\n"
            "        # QFNMX_QSA_FAST：rows=1、非量化、bf16 时走自研 split-K 稀疏注意力\n"
        ),
    ),
    # 25c. Gate QSA extend/plan debug prints & host syncs behind QFNMX_QSA_DBG=1
    PatchEntry(
        name="qsa_mp31_gate_plan_dbg",
        rel_path="srt/layers/attention/qwen_sparse_attn_backend.py",
        marker="XTS_S5000_GATE_QSA_PLAN_DBG",
        old=(
            "        # The table width is a host-side bound;\n"
            "        # assert on device so a short table fails loudly without a sync.\n"
            "        _need = (end_blocks * compress_ratio)\n"
            "        if bool((_need > token_slot_table.shape[1]).any()):\n"
            "            import sys as _sys\n"
            '            print("[QSA_PLAN_DBG] need=%s ratio=%s width=%s end_blocks=%s start_blocks=%s "\n'
            '                  "lengths=%s" % (int(_need.max()), compress_ratio, token_slot_table.shape[1],\n'
            "                                  end_blocks.tolist(), start_blocks.tolist(),\n"
            '                                  getattr(self, "_qfnmx_last_lengths", None)),\n'
            "                  file=_sys.stderr, flush=True)\n"
        ),
        new=(
            "        # The table width is a host-side bound;\n"
            "        # assert on device so a short table fails loudly without a sync.\n"
            "        # XTS_S5000_GATE_QSA_PLAN_DBG\n"
            "        import os as _os_qdbg\n"
            '        if _os_qdbg.environ.get("QFNMX_QSA_DBG", "0") == "1":\n'
            "            _need = (end_blocks * compress_ratio)\n"
            "            if bool((_need > token_slot_table.shape[1]).any()):\n"
            "                import sys as _sys\n"
            '                print("[QSA_PLAN_DBG] need=%s ratio=%s width=%s end_blocks=%s start_blocks=%s "\n'
            '                      "lengths=%s" % (int(_need.max()), compress_ratio, token_slot_table.shape[1],\n'
            "                                      end_blocks.tolist(), start_blocks.tolist(),\n"
            '                                      getattr(self, "_qfnmx_last_lengths", None)),\n'
            "                      file=_sys.stderr, flush=True)\n"
        ),
    ),
    PatchEntry(
        name="qsa_mp31_gate_write_plan_dbg",
        rel_path="srt/layers/attention/qwen_sparse_attn_backend.py",
        marker="XTS_S5000_GATE_QSA_WRITE_PLAN_DBG",
        old=(
            "        # multiple, so a matched prefix always covers whole groups. A\n"
            "        # misaligned prefix would leave a shared group half-written.\n"
            "        _bad = (prefix_lens % ratio != 0)\n"
            "        if bool(_bad.any()):\n"
            "            import sys as _sys\n"
            '            print("[QFNMX_QSA_WRITE_PLAN] misaligned prefix_lens=%s ratio=%d "\n'
            '                  "lengths=%s extend=%s" % (prefix_lens[_bad].tolist(), ratio,\n'
            "                  lengths[_bad].tolist(), extend_lens[_bad].tolist()),\n"
            "                  file=_sys.stderr, flush=True)\n"
        ),
        new=(
            "        # multiple, so a matched prefix always covers whole groups. A\n"
            "        # misaligned prefix would leave a shared group half-written.\n"
            "        # XTS_S5000_GATE_QSA_WRITE_PLAN_DBG\n"
            "        import os as _os_wdbg\n"
            '        if _os_wdbg.environ.get("QFNMX_QSA_DBG", "0") == "1":\n'
            "            _bad = (prefix_lens % ratio != 0)\n"
            "            if bool(_bad.any()):\n"
            "                import sys as _sys\n"
            '                print("[QFNMX_QSA_WRITE_PLAN] misaligned prefix_lens=%s ratio=%d "\n'
            '                      "lengths=%s extend=%s" % (prefix_lens[_bad].tolist(), ratio,\n'
            "                      lengths[_bad].tolist(), extend_lens[_bad].tolist()),\n"
            "                      file=_sys.stderr, flush=True)\n"
        ),
    ),
    PatchEntry(
        name="qsa_mp31_gate_meta_dbg",
        rel_path="srt/layers/attention/qwen_sparse_attn_backend.py",
        marker="XTS_S5000_GATE_QSA_META_DBG",
        old=(
            "                extend_seq_lens = forward_batch.extend_seq_lens\n"
            "                if extend_seq_lens is None:\n"
            '                    raise ValueError("QSA extend metadata requires extend_seq_lens")\n'
            "                import sys as _sys\n"
            '                print("[QSA_META_DBG] mode=%s bs=%s n_pos=%s extend=%s dtype=%s dev=%s lens=%s prefix=%s" % (\n'
            "                        forward_batch.forward_mode, batch_size, num_position_tokens,\n"
            '                        (extend_seq_lens.tolist() if hasattr(extend_seq_lens, "tolist") else extend_seq_lens),\n'
            "                        extend_seq_lens.dtype, extend_seq_lens.device,\n"
            '                        (sequence_lengths.tolist() if hasattr(sequence_lengths, "tolist") else sequence_lengths),\n'
            '                        (forward_batch.extend_prefix_lens.tolist()\n'
            '                         if getattr(forward_batch, "extend_prefix_lens", None) is not None\n'
            '                         and hasattr(forward_batch.extend_prefix_lens, "tolist")\n'
            '                         else getattr(forward_batch, "extend_prefix_lens", None))),\n'
            "                      file=_sys.stderr, flush=True)\n"
        ),
        new=(
            "                extend_seq_lens = forward_batch.extend_seq_lens\n"
            "                if extend_seq_lens is None:\n"
            '                    raise ValueError("QSA extend metadata requires extend_seq_lens")\n'
            "                # XTS_S5000_GATE_QSA_META_DBG\n"
            "                import os as _os_mdbg\n"
            '                if _os_mdbg.environ.get("QFNMX_QSA_DBG", "0") == "1":\n'
            "                    import sys as _sys\n"
            '                    print("[QSA_META_DBG] mode=%s bs=%s n_pos=%s extend=%s dtype=%s dev=%s lens=%s prefix=%s" % (\n'
            "                            forward_batch.forward_mode, batch_size, num_position_tokens,\n"
            '                            (extend_seq_lens.tolist() if hasattr(extend_seq_lens, "tolist") else extend_seq_lens),\n'
            "                            extend_seq_lens.dtype, extend_seq_lens.device,\n"
            '                            (sequence_lengths.tolist() if hasattr(sequence_lengths, "tolist") else sequence_lengths),\n'
            '                            (forward_batch.extend_prefix_lens.tolist()\n'
            '                             if getattr(forward_batch, "extend_prefix_lens", None) is not None\n'
            '                             and hasattr(forward_batch.extend_prefix_lens, "tolist")\n'
            '                             else getattr(forward_batch, "extend_prefix_lens", None))),\n'
            "                          file=_sys.stderr, flush=True)\n"
        ),
    ),
    # 26a. Enable GPU QSA graph_metadata kernels on MUSA devices
    PatchEntry(
        name="qsa_mp31_graph_metadata_musa",
        rel_path="srt/layers/attention/qsa/graph_metadata.py",
        marker="XTS_S5000_QSA_GRAPH_META_MUSA",
        old="    return torch.device(device).type == \"cuda\" and isinstance(pool, QSATokenToKVPool)\n",
        new=(
            "    # XTS_S5000_QSA_GRAPH_META_MUSA\n"
            "    return torch.device(device).type in (\"cuda\", \"musa\") and isinstance(pool, QSATokenToKVPool)\n"
        ),
    ),
    # 26b. Replace tuple-of-tuples draft graph metadata kernel with per-step loop on MUSA (Triton 3.2)
    PatchEntry(
        name="qsa_mp31_draft_graph_metadata_musa",
        rel_path="srt/layers/attention/qsa/graph_metadata.py",
        marker="XTS_S5000_QSA_DRAFT_GRAPH_META_MUSA",
        old=(
            "    if bs == 0:\n"
            "        return\n"
            "    _qsa_draft_graph_metadata_kernel[(bs, triton.cdiv(max_pages, 128), len(buffers))](\n"
        ),
        new=(
            "    if bs == 0:\n"
            "        return\n"
            "    # XTS_S5000_QSA_DRAFT_GRAPH_META_MUSA: Triton 3.2 on MUSA disallows tuple-of-tuples kernel args\n"
            '    if seq_lens.device.type == "musa":\n'
            "        _pad = max(0, min(int(num_padding or 0), bs))\n"
            "        _grid = (bs, triton.cdiv(max_pages, 128))\n"
            "        _stride = qsa_ring_stride(ratio)\n"
            "        for _step, _buf in enumerate(buffers):\n"
            "            _qsa_graph_row_metadata_kernel[_grid](\n"
            "                _buf[0],\n"
            "                _buf[1],\n"
            "                _buf[2],\n"
            "                _buf[3],\n"
            "                _buf[4],\n"
            "                _buf[5],\n"
            "                _buf[6],\n"
            "                _buf[7],\n"
            "                req_to_token,\n"
            "                row_stride,\n"
            "                max_pages,\n"
            "                RATIO=ratio,\n"
            "                STRIDE=_stride,\n"
            "                FULL_PAGE=full_page,\n"
            "                COMPRESSED_PAGE=compressed_page,\n"
            "                PAGE_BLOCK=128,\n"
            "                seq_lens_ptr=seq_lens,\n"
            "                req_pool_ptr=req_pool_indices,\n"
            "                row_prefix_lens_ptr=_buf[8],\n"
            "                bs=bs,\n"
            "                num_padding=_pad,\n"
            "                extend_len=0,\n"
            "                seq_offset=_step + 1,\n"
            "                MODE=0,\n"
            "                num_warps=1,\n"
            "            )\n"
            "        return\n"
            "    _qsa_draft_graph_metadata_kernel[(bs, triton.cdiv(max_pages, 128), len(buffers))](\n"
        ),
    ),
    # 26c. Propagate num_padding from EagleDraftCudaGraphRunner into QSA multi-step draft metadata
    PatchEntry(
        name="eagle_draft_cg_set_num_padding",
        rel_path="srt/speculative/eagle_draft_cuda_graph_runner.py",
        marker="XTS_S5000_DRAFT_CG_NUM_PADDING",
        old=(
            "        # forward_batch.batch_size was overwritten to bs above when padding.\n"
            "        self.draft_attn_backend.init_forward_metadata_out_graph(forward_batch)\n"
        ),
        new=(
            "        # XTS_S5000_DRAFT_CG_NUM_PADDING: propagate padding count to QSA multi-step draft metadata\n"
            "        forward_batch.num_padding = bs - raw_bs\n"
            "        # forward_batch.batch_size was overwritten to bs above when padding.\n"
            "        self.draft_attn_backend.init_forward_metadata_out_graph(forward_batch)\n"
        ),
    ),
    # 27a. Zero padded TARGET_VERIFY rows in causal_conv1d_update when conv_state_batch_coord == pad_slot_id
    PatchEntry(
        name="causal_conv1d_update_zero_pad",
        rel_path="kernels/ops/mamba/causal_conv1d_triton.py",
        marker="XTS_S5000_CONV1D_ZERO_PAD_VERIFY",
        old=(
            "    # adopt the strategy in vLLM that overwrite on 'x' directly, rather than creating a new tensor 'o'\n"
            "    out = torch.empty_like(x)\n"
        ),
        new=(
            "    # adopt the strategy in vLLM that overwrite on 'x' directly, rather than creating a new tensor 'o'\n"
            "    # XTS_S5000_CONV1D_ZERO_PAD_VERIFY: zero padded verify rows skipped by conv_state_batch_coord == pad_slot_id\n"
            "    out = torch.zeros_like(x) if (conv_state_indices is not None and intermediate_conv_window is not None) else torch.empty_like(x)\n"
        ),
    ),
    # 27b. Zero T==0 padded varlen (TARGET_VERIFY) rows in fused_sigmoid_gating_recurrent to avoid Arena NaN
    PatchEntry(
        name="gdn_verify_zero_varlen_out",
        rel_path="kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py",
        marker="XTS_S5000_GDN_VERIFY_ZERO_VARLEN_OUT",
        old="    o = q.new_empty(NK, *v.shape)\n",
        new=(
            "    # XTS_S5000_GDN_VERIFY_ZERO_VARLEN_OUT: zero T==0 padded varlen (TARGET_VERIFY) rows to prevent Arena NaN -> topk_ids=0x7fffffff IMA\n"
            "    o = q.new_zeros(NK, *v.shape) if cu_seqlens is not None else q.new_empty(NK, *v.shape)\n"
        ),
    ),
    # 27c. Pack expert upper bound E into topk passed to libmusa_nvfp4_moe for defensive bounds guard
    PatchEntry(
        name="modelopt_nvfp4_moe_pack_e_bound",
        rel_path="srt/layers/quantization/modelopt_quant.py",
        marker="XTS_S5000_NVFP4_PACK_E_BOUND",
        old=(
            "                I,\n"
            "                topk,\n"
            "                1 if topk_ids.dtype == torch.int64 else 0,\n"
        ),
        new=(
            "                I,\n"
            "                topk | (E << 16),  # XTS_S5000_NVFP4_PACK_E_BOUND\n"
            "                1 if topk_ids.dtype == torch.int64 else 0,\n"
        ),
    ),
    # 27d. Sync PLE working state slots on HybridLinearAttnBackend CUDA graph replay
    PatchEntry(
        name="hybrid_linear_attn_refresh_ple_slots",
        rel_path="srt/layers/attention/hybrid_linear_attn_backend.py",
        marker="XTS_S5000_REFRESH_PLE_SLOTS_BUF",
        old=(
            "    def init_forward_metadata_out_graph(\n"
            "        self,\n"
            "        forward_batch: ForwardBatch,\n"
            "        in_capture: bool = False,\n"
            "    ):\n"
            "        for attn_backend in self.attn_backend_list:\n"
            "            attn_backend.init_forward_metadata_out_graph(\n"
            "                forward_batch, in_capture=in_capture\n"
            "            )\n"
        ),
        new=(
            "    def init_forward_metadata_out_graph(\n"
            "        self,\n"
            "        forward_batch: ForwardBatch,\n"
            "        in_capture: bool = False,\n"
            "    ):\n"
            "        for attn_backend in self.attn_backend_list:\n"
            "            attn_backend.init_forward_metadata_out_graph(\n"
            "                forward_batch, in_capture=in_capture\n"
            "            )\n"
            "        # XTS_S5000_REFRESH_PLE_SLOTS_BUF: keep PLE working slots in sync on CUDA graph replay\n"
            '        _sbuf = getattr(self, "_qfnmx_slots_buf", None)\n'
            "        _mcache = getattr(\n"
            '            getattr(self.linear_attn_backend, "forward_metadata", None),\n'
            '            "mamba_cache_indices",\n'
            "            None,\n"
            "        )\n"
            "        if _sbuf is not None and _mcache is not None:\n"
            "            _n = min(_sbuf.numel(), _mcache.numel())\n"
            "            _sbuf[:_n].copy_(_mcache[:_n].clamp(min=0).to(dtype=_sbuf.dtype))\n"
        ),
    ),
    # 27e. Pass num_padding=bs - raw_bs into EagleDraftExtendCudaGraphRunner fb_view
    PatchEntry(
        name="eagle_draft_extend_cg_num_padding",
        rel_path="srt/speculative/eagle_draft_extend_cuda_graph_runner.py",
        marker="XTS_S5000_DRAFT_EXTEND_CG_NUM_PADDING",
        old=(
            '            out_cache_loc_dsv4=getattr(forward_batch, "out_cache_loc_dsv4", None),\n'
            "            spec_info=forward_batch.spec_info,\n"
            "        )\n"
            "        self.draft_extend_attn_backend.init_forward_metadata_out_graph(fb_view)\n"
        ),
        new=(
            '            out_cache_loc_dsv4=getattr(forward_batch, "out_cache_loc_dsv4", None),\n'
            "            num_padding=bs - raw_bs,  # XTS_S5000_DRAFT_EXTEND_CG_NUM_PADDING\n"
            "            spec_info=forward_batch.spec_info,\n"
            "        )\n"
            "        self.draft_extend_attn_backend.init_forward_metadata_out_graph(fb_view)\n"
        ),
    ),
    # Default enable_cache_report=True with --no-enable-cache-report opt-out.
    PatchEntry(
        name="server_args_cache_report_default_true",
        rel_path="srt/server_args.py",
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
            print(
                f"[FAIL] {p.name}: expected 1 occurrence of anchor in {fpath}, found {cnt}"
            )
            ok = False
            continue
        bak = fpath.with_name(fpath.name + ".bak_qwen4")
        if not bak.exists():
            shutil.copy2(fpath, bak)
        fpath.write_text(text.replace(p.old, p.new, 1), encoding="utf-8")
        print(f"[ ok ] {p.name}")
    tools_dir = pathlib.Path(__file__).resolve().parent
    common_dir = tools_dir.parents[1] / "common" / "patches"
    for mod_name, fname, allow_kw in (
        ("xts_patch_dsv41_1214", "patch_dsv41_encoding_1214.py", "allow_missing_dsv41"),
        ("xts_patch_qwen4_serving_chat", "patch_qwen4_serving_chat.py", "allow_missing_target"),
    ):
        patcher = common_dir / fname
        if not patcher.is_file():
            patcher = tools_dir / fname
        spec = importlib.util.spec_from_file_location(mod_name, patcher)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load common patcher: {patcher}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        if mod.apply_or_check(sgl_root, check_only=check_only, **{allow_kw: True}) != 0:
            ok = False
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
