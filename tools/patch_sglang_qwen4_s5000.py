#!/usr/bin/env python3
"""Idempotent anchored patcher for SGLang (sgl-musa52) to support official
RadixArk/Qwen4-35B-A3B-NVFP4 on MTT S5000 (mp_31).

Usage:
  python3 patch_sglang_qwen4_s5000.py --sglang-root /path/to/sglang/python/sglang --check
  python3 patch_sglang_qwen4_s5000.py --sglang-root /path/to/sglang/python/sglang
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
