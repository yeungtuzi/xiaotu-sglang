#!/usr/bin/env python3
"""Build an isolated SGLang overlay combining vendor MUSA runtime + Qwen4/NVFP4/PLE/QSA/MUSA-arch.

Never modifies vendor site-packages/sglang or /home/lf/sglang-m1000/.
All changes live in /home/lf/xiaotu-sglang-overlay/sglang (used via PYTHONPATH).
"""

from __future__ import annotations

import importlib.util
import os
import py_compile
import shutil
import sys
from pathlib import Path

VENDOR_SGLANG_DEFAULT = Path(
    "/home/lf/miniforge3/envs/sglang-py310/lib/python3.10/site-packages/sglang"
)
MUSA_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MUSA_ROOT.parent
XIAOTU_SGLANG = MUSA_ROOT / "src" / "python" / "sglang"
OVERLAY_ROOT_DEFAULT = Path("/home/lf/xiaotu-sglang-overlay")


def must_replace(path: Path, old: str, new: str, label: str, count: int = 1) -> None:
    text = path.read_text()
    n = text.count(old)
    if n < count:
        raise RuntimeError(f"[{label}] anchor not found in {path}: {old[:120]!r}")
    if count == 0:
        updated = text.replace(old, new)
    else:
        updated = text.replace(old, new, count)
    path.write_text(updated)


def append_once(path: Path, marker: str, block: str) -> None:
    text = path.read_text()
    if marker in text:
        return
    if not text.endswith("\n"):
        text += "\n"
    path.write_text(text + block)


def copy_clean_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        symlinks=False,
    )


def overlay_new_files(xiaotu_src: Path, vendor_src: Path, overlay_dst: Path) -> list[Path]:
    """Copy all files in xiaotu-sglang that do NOT exist in vendor."""
    copied: list[Path] = []
    explicit_override: set[str] = set()
    for p in sorted(xiaotu_src.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
            continue
        rel = p.relative_to(xiaotu_src).as_posix()
        vp = vendor_src / rel
        if (not vp.exists()) or (rel in explicit_override):
            out = overlay_dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out)
            copied.append(out)
    return copied


def patch_additive_shims(overlay: Path) -> list[Path]:
    patched: list[Path] = []

    # 1. srt/runtime_context.py
    p = overlay / "srt/runtime_context.py"
    must_replace(
        p,
        '        "attn_input_scattered": False,\n',
        """        "defer_moe_finalize": False,
        "lora_batch_layout": None,
        "attn_tp_sequence_sharded": False,
        "ascend_allgather_row_sizes": None,
        "sp_active": False,
        "sp_moe_keeps_local_rows": False,
        "multi_stream": False,
        "attn_input_scattered": False,
""",
        "runtime_context.forward_flags_defaults",
    )
    append_once(
        p,
        "# === XIAOTU_M1000_RUNTIME_CONTEXT_SHIM ===",
        '''

# === XIAOTU_M1000_RUNTIME_CONTEXT_SHIM ===
from enum import Enum as _XtEnum, auto as _xt_auto


class LoRABatchLayout(_XtEnum):
    DP_LOCAL = _xt_auto()
    TP_GLOBAL = _xt_auto()


class _XiaotuPlatformProxy:
    @property
    def is_cuda(self) -> bool:
        from sglang.srt.utils.common import is_cuda
        return is_cuda()

    @property
    def is_musa(self) -> bool:
        from sglang.srt.utils.common import is_musa
        return is_musa()

    @property
    def is_hip(self) -> bool:
        from sglang.srt.utils.common import is_hip
        return is_hip()

    @property
    def is_npu(self) -> bool:
        from sglang.srt.utils.common import is_npu
        return is_npu()

    @property
    def is_blackwell(self) -> bool:
        from sglang.srt.utils.common import is_blackwell_supported
        return is_blackwell_supported()

    @property
    def is_sm100(self) -> bool:
        from sglang.srt.utils.common import is_sm100_supported
        return is_sm100_supported()

    @property
    def is_sm120(self) -> bool:
        from sglang.srt.utils.common import is_sm120_supported
        return is_sm120_supported()

    def __getattr__(self, name: str):
        return False


_XIAOTU_PLATFORM = _XiaotuPlatformProxy()


def get_platform():
    return _XIAOTU_PLATFORM


def linear_attn_parallel_group() -> str:
    return "tp" if getattr(get_parallel(), "enable_cp_tp_group_sharing", False) else "attn_tp"


_XIAOTU_PC_PROPS = {
    "attn_dp_enabled": property(
        lambda self: bool(
            getattr(self, "enable_dp_attention", False)
            and getattr(self, "attn_dp_size", 1) > 1
        )
    ),
    "enable_cp_tp_group_sharing": property(lambda self: False),
    "enable_layernorm_sp": property(lambda self: False),
    "layernorm_sp_min_tokens": property(lambda self: 0),
}
for _pc_k, _pc_v in _XIAOTU_PC_PROPS.items():
    if not hasattr(ParallelContext, _pc_k):
        setattr(ParallelContext, _pc_k, _pc_v)
''',
    )
    patched.append(p)

    # 2. srt/utils/common.py
    p = overlay / "srt/utils/common.py"
    append_once(
        p,
        "# === XIAOTU_M1000_COMMON_SHIM ===",
        '''

# === XIAOTU_M1000_COMMON_SHIM ===
def is_sm120() -> bool:
    return is_sm120_supported()


def is_gfx1250_supported() -> bool:
    return False


def use_mtt() -> bool:
    return get_bool_env_var("SGLANG_USE_MTT", "0") and is_musa()


def use_mtt_attn() -> bool:
    return (get_bool_env_var("SGLANG_USE_MTT_ATTN", "0") and is_musa()) or use_mtt()


def use_mtt_indexer() -> bool:
    return (get_bool_env_var("SGLANG_USE_MTT_INDEXER", "0") and is_musa()) or use_mtt()


def use_mtt_f8gemm() -> bool:
    return (get_bool_env_var("SGLANG_USE_MTT_F8GEMM", "0") and is_musa()) or use_mtt()


def use_mtt_hgemm() -> bool:
    return (get_bool_env_var("SGLANG_USE_MTT_HGEMM", "0") and is_musa()) or use_mtt()


def use_mtt_epi_qkv() -> bool:
    return (get_bool_env_var("SGLANG_USE_MTT_EPI_QKV", "0") and is_musa()) or use_mtt()


def use_mtt_moe() -> bool:
    return (get_bool_env_var("SGLANG_USE_MTT_MOE", "0") and is_musa()) or use_mtt()


def make_layers(
    num_hidden_layers: int,
    layer_fn,
    pp_rank=None,
    pp_size=None,
    prefix: str = "",
    return_tuple: bool = False,
    offloader_kwargs=None,
    final_read=None,
    stage_facts=None,
):
    from sglang.srt.layers.utils.layer_list import make_layers as _impl

    return _impl(
        num_hidden_layers,
        layer_fn,
        pp_rank=pp_rank,
        pp_size=pp_size,
        prefix=prefix,
        return_tuple=return_tuple,
        offloader_kwargs=offloader_kwargs,
        final_read=final_read,
        stage_facts=stage_facts,
    )
''',
    )
    patched.append(p)

    # 3. srt/layers/utils/common.py
    p = overlay / "srt/layers/utils/common.py"
    append_once(
        p,
        "# === XIAOTU_ADD_PREFIX_SHIM ===",
        "\n# === XIAOTU_ADD_PREFIX_SHIM ===\nfrom sglang.srt.utils.common import add_prefix  # noqa: F401\n",
    )
    patched.append(p)

    # 4. srt/layers/attention/linear/utils.py
    p = overlay / "srt/layers/attention/linear/utils.py"
    append_once(
        p,
        "# === XIAOTU_LINEAR_UTILS_SHIM ===",
        '''

# === XIAOTU_LINEAR_UTILS_SHIM ===
def pp_spec_stable_rows_enabled() -> bool:
    import os
    return os.environ.get("SGLANG_PP_SPEC_STABLE_ROWS", "0") == "1"


def select_verify_intermediate_state_indices(
    default_indices, req_pool_indices, valid, pool_size: int
):
    if not pp_spec_stable_rows_enabled():
        return default_indices
    import torch
    req_rows = req_pool_indices[: valid.shape[0]]
    return torch.where(valid, req_rows, torch.full_like(req_rows, pool_size)).to(torch.int32)
''',
    )
    patched.append(p)

    # 5. srt/layers/aux_hidden_states.py
    p = overlay / "srt/layers/aux_hidden_states.py"
    append_once(
        p,
        "# === XIAOTU_AUX_HIDDEN_SHIM ===",
        '''

# === XIAOTU_AUX_HIDDEN_SHIM ===
class AuxHiddenStateList(list):
    """Retain aux snapshots independently of storage reused by later layers."""

    def capture(self, hidden: torch.Tensor, *, owned: bool = False) -> None:
        self.append(hidden if owned else hidden.clone())
''',
    )
    patched.append(p)

    # 6. srt/layers/cp/utils.py
    p = overlay / "srt/layers/cp/utils.py"
    append_once(
        p,
        "# === XIAOTU_CP_UTILS_SHIM ===",
        '''

# === XIAOTU_CP_UTILS_SHIM ===
def is_cp_active(forward_batch) -> bool:
    forward_mode = getattr(forward_batch, "forward_mode", None)
    if forward_mode is None or not forward_mode.is_context_parallel_extend():
        return False
    strategy = get_cp_strategy()
    if strategy is None:
        return False
    input_ids = getattr(forward_batch, "input_ids", None)
    if input_ids is None:
        return False
    return strategy.can_apply(len(input_ids), forward_batch)


def is_mla_cp_enabled() -> bool:
    try:
        from sglang.srt.layers.cp.base import is_cp_enabled

        if not is_cp_enabled():
            return False
    except Exception:
        from sglang.srt.runtime_context import get_parallel

        if getattr(get_parallel(), "attn_cp_size", 1) <= 1:
            return False
    try:
        from sglang.srt.layers.dp_attention import uses_mla_backend

        return bool(uses_mla_backend())
    except Exception:
        return False


def is_mla_cp_active(forward_batch) -> bool:
    return is_mla_cp_enabled() and is_cp_active(forward_batch)


def cp_gather_full_sequence_states(sharded_states, forward_batch, stream=None):
    assert is_cp_active(forward_batch)
    strategy = get_cp_strategy()
    assert strategy is not None
    assert sharded_states is not None
    assert getattr(forward_batch, "attn_cp_metadata", None) is not None
    return strategy.gather_hidden_states(sharded_states, forward_batch, stream)


if "__all__" in globals():
    __all__.extend(
        [
            "is_cp_active",
            "is_mla_cp_enabled",
            "is_mla_cp_active",
            "cp_gather_full_sequence_states",
        ]
    )
''',
    )
    patched.append(p)

    # 7. srt/layers/dp_attention.py
    p = overlay / "srt/layers/dp_attention.py"
    append_once(
        p,
        "# === XIAOTU_DP_ATTN_SHIM ===",
        '''

# === XIAOTU_DP_ATTN_SHIM ===
def can_use_dp_reduce_scatter() -> bool:
    if not world_dp_gather_enabled():
        return True
    parallel = get_parallel()
    return parallel.tp_size == parallel.num_dp_ranks * parallel.attn_tp_size
''',
    )
    patched.append(p)

    # 8. srt/layers/moe/utils.py & srt/layers/moe/__init__.py
    p = overlay / "srt/layers/moe/utils.py"
    append_once(
        p,
        "# === XIAOTU_MOE_UTILS_SHIM ===",
        '''

# === XIAOTU_MOE_UTILS_SHIM ===
from enum import Enum as _XtMoeEnum


class FlashinferA2ADispatchType(_XtMoeEnum):
    BF16 = "bf16"
    NVFP4 = "nvfp4"
    MXFP8 = "mxfp8"


def get_flashinfer_a2a_dispatch_type() -> FlashinferA2ADispatchType:
    return FlashinferA2ADispatchType.BF16


def is_moe_input_scattered_across_dp_ranks() -> bool:
    return (
        not get_moe_a2a_backend().is_none()
        or should_use_flashinfer_cutlass_moe_fp4_allgather()
        or getattr(get_parallel(), "dwdp_size", 1) > 1
    )


def can_merge_post_experts_all_reduce() -> bool:
    parallel = get_parallel()
    return (
        parallel.moe_ep_size > 1
        and parallel.moe_tp_size > 1
        and parallel.moe_dp_size == 1
    )


def post_experts_reduction_group():
    parallel = get_parallel()
    if can_merge_post_experts_all_reduce():
        return parallel.tp_group
    if parallel.moe_ep_size > 1:
        return parallel.moe_ep_group
    return parallel.moe_tp_group


def post_experts_output_is_complete(*, is_tp_path: bool) -> bool:
    if getattr(get_parallel(), "dwdp_size", 1) > 1:
        return True
    if should_use_flashinfer_cutlass_moe_fp4_allgather():
        return True
    if is_tp_path:
        return get_parallel().moe_tp_size <= 1
    return get_parallel().moe_ep_size <= 1


def post_experts_sum_is_one_all_reduce() -> bool:
    return (
        get_moe_a2a_backend().is_none()
        and not post_experts_output_is_complete(is_tp_path=True)
        and getattr(get_parallel(), "moe_tp_size", 1) > 1
        and not get_moe_a2a_backend().is_deepep()
    )


def sum_post_experts_output(hidden_states: torch.Tensor) -> torch.Tensor:
    import os as _os
    if _os.environ.get("QFNMX_SKIP_MOE_AR", "0") == "1":
        return hidden_states
    parallel = get_parallel()
    reduce_ep = parallel.moe_ep_size > 1 and not post_experts_output_is_complete(is_tp_path=False)
    reduce_tp = parallel.moe_tp_size > 1 and not post_experts_output_is_complete(is_tp_path=True)
    if reduce_ep and reduce_tp and can_merge_post_experts_all_reduce():
        return parallel.tp_group.all_reduce(hidden_states)
    if reduce_ep:
        hidden_states = parallel.moe_ep_group.all_reduce(hidden_states)
    if reduce_tp:
        hidden_states = parallel.moe_tp_group.all_reduce(hidden_states)
    return hidden_states
''',
    )
    patched.append(p)

    p = overlay / "srt/layers/moe/__init__.py"
    append_once(
        p,
        "# === XIAOTU_MOE_INIT_SHIM ===",
        '''

# === XIAOTU_MOE_INIT_SHIM ===
from sglang.srt.layers.moe.utils import (  # noqa: F401
    FlashinferA2ADispatchType,
    can_merge_post_experts_all_reduce,
    get_flashinfer_a2a_dispatch_type,
    is_moe_input_scattered_across_dp_ranks,
    post_experts_output_is_complete,
    post_experts_reduction_group,
    post_experts_sum_is_one_all_reduce,
    sum_post_experts_output,
)
''',
    )
    patched.append(p)

    # 9. kernels/ops/layernorm/mhc.py
    p = overlay / "kernels/ops/layernorm/mhc.py"
    append_once(
        p,
        "def hc_contract(",
        '''

def hc_contract(x: torch.Tensor, n: int) -> torch.Tensor:
    return x.unflatten(-1, (n, -1)).mean(dim=-2)


def hc_expand(x: torch.Tensor, n: int) -> torch.Tensor:
    return x.repeat(1, n)
''',
    )
    patched.append(p)

    # 10. srt/layers/flashinfer_comm_fusion.py
    p = overlay / "srt/layers/flashinfer_comm_fusion.py"
    append_once(
        p,
        "def uses_cutedsl_ar_fusion(",
        '''

def uses_cutedsl_ar_fusion() -> bool:
    return False
''',
    )
    patched.append(p)

    # 11. srt/layers/quantization/fp8_utils.py
    p = overlay / "srt/layers/quantization/fp8_utils.py"
    append_once(
        p,
        "def emit_transposed_bpreshuffle_scale(",
        '''

def emit_transposed_bpreshuffle_scale(m: int, *, on_bpreshuffle_gfx95: bool) -> bool:
    return bool(on_bpreshuffle_gfx95 and m >= 2)


def view_aiter_fused_rms_transposed_fp8_scale_tuple(value):
    return value
''',
    )
    patched.append(p)

    # 12. srt/layers/quantization/unquant.py
    p = overlay / "srt/layers/quantization/unquant.py"
    append_once(
        p,
        "def precompile_sm107_splitk_tactics(",
        '''

def precompile_sm107_splitk_tactics(*args, **kwargs):
    return None
''',
    )
    patched.append(p)

    # 13. srt/layers/quantization/mxfp4_flashinfer_trtllm_moe.py (if absent in vendor)
    p = overlay / "srt/layers/quantization/mxfp4_flashinfer_trtllm_moe.py"
    if not p.exists():
        p.write_text(
            "def can_fuse_all_reduce(*args, **kwargs) -> bool:\n    return False\n"
        )
        patched.append(p)

    # 14. srt/layers/cp/interleave.py
    p = overlay / "srt/layers/cp/interleave.py"
    append_once(
        p,
        "def attn_cp_interleave_gather(",
        '''

def attn_cp_interleave_gather(hidden_states):
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        use_symmetric_memory,
    )
    from sglang.srt.layers.dp_attention import (
        attn_cp_all_gather_into_tensor,
        is_allocation_symmetric,
    )
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    with use_symmetric_memory(
        parallel.attn_cp_group, disabled=not is_allocation_symmetric()
    ):
        gathered = hidden_states.new_empty(
            (hidden_states.shape[0] * parallel.attn_cp_size, *hidden_states.shape[1:])
        )
    attn_cp_all_gather_into_tensor(gathered, hidden_states.contiguous())
    return gathered
''',
    )
    patched.append(p)

    # 15. srt/environ.py
    p = overlay / "srt/environ.py"
    must_replace(
        p,
        "    SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ = EnvInt(4096)\n",
        """    SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ = EnvInt(4096)
    # === XIAOTU_M1000_QWEN4_ENVS ===
    SGLANG_USE_ATTN_TP_NGRAM = EnvBool(False)
    SGLANG_ENABLE_QWEN4_PLE_FUSION = EnvBool(True)
    SGLANG_QSA_USE_FP8_INDEXER = EnvBool(False)
    SGLANG_QSA_USE_FP4_INDEXER = EnvBool(False)
    SGLANG_QSA_FUSED_FP4_GATHER = EnvBool(True)
    SGLANG_QSA_VECTOR_PREFILL_GATHER = EnvBool(True)
    SGLANG_QSA_OFFLOAD_HOT_TAIL_GATHER = EnvBool(True)
    SGLANG_QSA_PREFILL_MULTI_WARP = EnvBool(False)
    SGLANG_QSA_PREFILL_PACKED_KV = EnvBool(False)
    SGLANG_QSA_SORT_TOPK = EnvBool(True)
    SGLANG_QSA_ATTN_FP8 = EnvBool(False)
    SGLANG_QSA_ATTN_FP4 = EnvBool(False)
    SGLANG_QSA_FUSED_SPARSE_DECODE = EnvBool(True)
    SGLANG_HC_MIX_TRITON = EnvBool(True)
    SGLANG_HC_MIX_W8A8_PREFILL = EnvBool(True)
    SGLANG_HC_NORM_FOLD = EnvBool(False)
    SGLANG_HC_DECODE_FUSION = EnvBool(True)
    SGLANG_QWEN4_PLE_FILE_DIR = EnvStr(lambda: _default_cache_subdir("ple"))
    SGLANG_QWEN4_PLE_FILE_PREFETCH = EnvBool(True)
    SGLANG_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK = EnvBool(False)
    SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB = EnvFloat(8.0)
    SGLANG_QWEN4_PLE_FILE_RSS_INTERVAL_S = EnvFloat(30.0)
    SGLANG_QWEN4_PLE_FILE_RSS_LRU = EnvBool(True)
    SGLANG_DEBUG_QSA_KV_OFFLOAD_VERIFY = EnvBool(False)
    SGLANG_USE_QSA_KV_OFFLOAD_TORCH_RESOLVE = EnvBool(False)
    SGLANG_CUTE_AOT_CACHE_DIR = EnvStr(lambda: _default_cache_subdir("cute_aot"))
    SGLANG_JIT_DEBUG_TRACE = EnvStr(None)
    SGLANG_OPT_CUTEDSL_EP_DEFERRED_FINALIZE = EnvBool(False)
""",
        "environ.qwen4_qsa_hc_envs",
    )
    patched.append(p)

    # 16. srt/layers/vocab_parallel_embedding.py
    p = overlay / "srt/layers/vocab_parallel_embedding.py"
    must_replace(
        p,
        """        use_attn_tp_group: bool = False,
        use_presharded_weights: bool = False,
    ):
        super().__init__()
        self.quant_config = quant_config""",
        """        use_attn_tp_group: bool = False,
        use_presharded_weights: bool = False,
        output_dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.output_dtype = output_dtype
        self.quant_config = quant_config""",
        "vocab_parallel_embedding.init_output_dtype",
    )
    must_replace(
        p,
        """            else:
                # Reduce across all the model parallel GPUs.
                output_parallel = tensor_model_parallel_all_reduce(output_parallel)
        return output_parallel""",
        """            else:
                # Reduce across all the model parallel GPUs.
                output_parallel = tensor_model_parallel_all_reduce(output_parallel)
        if (
            getattr(self, "output_dtype", None) is not None
            and output_parallel.dtype != self.output_dtype
        ):
            output_parallel = output_parallel.to(self.output_dtype)
        return output_parallel""",
        "vocab_parallel_embedding.forward_output_dtype",
    )
    patched.append(p)

    # 12. srt/arg_groups/fields/device.py (default sleep_on_idle=True with opt-out)
    p = overlay / "srt/arg_groups/fields/device.py"
    if p.is_file():
        text = p.read_text(encoding="utf-8")
        orig_text = text
        if "from sglang.srt.arg_groups.arg_utils import A, Derived" in text:
            if "\nimport argparse\n" not in text:
                text = text.replace(
                    "from typing import (",
                    "import argparse\nfrom typing import (",
                    1,
                )
            text = text.replace(
                "from sglang.srt.arg_groups.arg_utils import A, Derived",
                "from sglang.srt.arg_groups.arg_utils import A, Arg, Derived",
                1,
            )
        old_sleep = (
            '    sleep_on_idle: A[bool, "Reduce CPU usage when sglang is idle."] = False'
        )
        new_sleep = (
            "    sleep_on_idle: A[\n"
            "        bool,\n"
            "        Arg(\n"
            '            help="Reduce CPU usage when sglang is idle (enabled by default in xiaotu-sglang; pass --no-sleep-on-idle to disable).",\n'
            "            action=argparse.BooleanOptionalAction,\n"
            "        ),\n"
            "    ] = True"
        )
        if old_sleep in text:
            text = text.replace(old_sleep, new_sleep, 1)
        if text != orig_text:
            p.write_text(text, encoding="utf-8")
            patched.append(p)

    # 13. srt/arg_groups/fields/serving.py (default enable_cache_report=True with opt-out)
    p = overlay / "srt/arg_groups/fields/serving.py"
    if p.is_file():
        text = p.read_text(encoding="utf-8")
        orig_text = text
        if "\nimport argparse\nimport json\n" not in text:
            text = text.replace(
                "from __future__ import annotations\n\nimport json\n",
                "from __future__ import annotations\n\nimport argparse\nimport json\n",
                1,
            )
        old_cache = (
            "    enable_cache_report: A[\n"
            "        bool,\n"
            '        "Return number of cached tokens in usage.prompt_tokens_details for each openai request.",\n'
            "    ] = False"
        )
        new_cache = (
            "    enable_cache_report: A[\n"
            "        bool,\n"
            "        Arg(\n"
            '            help="Return number of cached tokens in usage.prompt_tokens_details for each openai request (enabled by default in xiaotu-sglang; pass --no-enable-cache-report to disable).",\n'
            "            action=argparse.BooleanOptionalAction,\n"
            "        ),\n"
            "    ] = True"
        )
        if old_cache in text:
            text = text.replace(old_cache, new_cache, 1)
        if text != orig_text:
            p.write_text(text, encoding="utf-8")
            patched.append(p)

    return patched


def patch_qwen4_hooks(overlay: Path) -> list[Path]:
    patched: list[Path] = []

    # 1. srt/configs/__init__.py
    p = overlay / "srt/configs/__init__.py"
    must_replace(
        p,
        "from sglang.srt.configs.qwen3_next import Qwen3NextConfig",
        """from sglang.srt.configs.qwen3_next import Qwen3NextConfig
from sglang.srt.configs.qwen4_exp import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
)""",
        "configs.__init__.import",
    )
    must_replace(
        p,
        '    "Qwen3NextConfig",\n',
        '    "Qwen3NextConfig",\n    "Qwen4ExpConfig",\n    "Qwen4ExpTextConfig",\n    "Qwen4ExpVisionConfig",\n',
        "configs.__init__.all",
    )
    patched.append(p)

    # 2. srt/configs/model_config.py
    p = overlay / "srt/configs/model_config.py"
    must_replace(
        p,
        """        if quant_algo == "MIXED_PRECISION":
            quantized_layers = json_quant_configs.get("quantized_layers") or {}
            has_modelopt_nvfp4_layers = any(
                str(layer_info.get("quant_algo", "")).upper()
                in ("NVFP4", "W4A16_NVFP4")
                for layer_info in quantized_layers.values()
                if isinstance(layer_info, dict)
            )
            if has_modelopt_nvfp4_layers:
                return {"quant_method": "modelopt_mixed", "quant_algo": quant_algo}
            return {"quant_method": "w4afp8", "quant_algo": quant_algo}""",
        """        if quant_algo == "MIXED_PRECISION":
            quantized_layers = json_quant_configs.get("quantized_layers") or {}
            has_modelopt_nvfp4_layers = any(
                str(layer_info.get("quant_algo", "")).upper()
                in ("NVFP4", "W4A16_NVFP4")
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
            if has_modelopt_nvfp4_layers or has_group_nvfp4:
                return {"quant_method": "modelopt_mixed", "quant_algo": quant_algo}
            return {"quant_method": "w4afp8", "quant_algo": quant_algo}""",
        "model_config.mixed_precision_config_groups",
    )
    must_replace(
        p,
        '        if is_draft_model and self.hf_config.architectures[0] == "Qwen3NextForCausalLM":',
        """        if is_draft_model and self.hf_config.architectures[0] in (
            "Qwen4ExpForConditionalGeneration",
            "Qwen4MoeForConditionalGeneration",
        ):
            self.hf_config.architectures[0] = "Qwen4ExpForCausalLMMTP"
            self.hf_config.num_nextn_predict_layers = 1

        if is_draft_model and self.hf_config.architectures[0] == "Qwen3NextForCausalLM":""",
        "model_config.qwen4_mtp_draft",
    )
    patched.append(p)

    # 3. srt/models/qwen3_5.py
    p = overlay / "srt/models/qwen3_5.py"
    must_replace(
        p,
        """class Qwen3_5LinearDecoderLayer(nn.Module):
    \"\"\"Qwen3.5 Decoder Layer with Linear Attention (GatedDeltaNet).\"\"\"

    def __init__(
        self,
        config: Qwen3_5TextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:""",
        """_QWEN3_5_MOE_TEXT_MODEL_TYPES = ("qwen3_5_moe_text", "qwen4_exp_text", "qwen4_moe_text")


def _qwen3_5_is_moe(config) -> bool:
    return getattr(config, "model_type", None) in _QWEN3_5_MOE_TEXT_MODEL_TYPES


class Qwen3_5LinearDecoderLayer(nn.Module):
    \"\"\"Qwen3.5 Decoder Layer with Linear Attention (GatedDeltaNet).\"\"\"

    def __init__(
        self,
        config: Qwen3_5TextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
        build_stages: bool = True,
    ) -> None:""",
        "qwen3_5.linear_decoder_init",
    )
    must_replace(
        p,
        """class Qwen3_5AttentionDecoderLayer(nn.Module):
    \"\"\"Qwen3.5 Decoder Layer with Full Attention.\"\"\"

    def __init__(
        self,
        config: Qwen3_5TextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:""",
        """class Qwen3_5AttentionDecoderLayer(nn.Module):
    \"\"\"Qwen3.5 Decoder Layer with Full Attention.\"\"\"

    def __init__(
        self,
        config: Qwen3_5TextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
        build_stages: bool = True,
    ) -> None:""",
        "qwen3_5.attn_decoder_init",
    )
    must_replace(
        p,
        'if config.model_type == "qwen3_5_moe_text":',
        "if config.model_type in _QWEN3_5_MOE_TEXT_MODEL_TYPES:",
        "qwen3_5.linear_moe_check",
    )
    must_replace(
        p,
        'elif config.model_type == "qwen3_5_moe_text":',
        "elif config.model_type in _QWEN3_5_MOE_TEXT_MODEL_TYPES:",
        "qwen3_5.attn_moe_check",
    )
    must_replace(
        p,
        'if getattr(text_config, "model_type", None) != "qwen3_5_moe_text":',
        'if getattr(text_config, "model_type", None) not in _QWEN3_5_MOE_TEXT_MODEL_TYPES:',
        "qwen3_5.prepare_model_init_check",
    )
    must_replace(
        p,
        """        def get_layer(idx: int, prefix: str):
            layer_type = config.layers_block_type[idx]
            layer_class = ALL_DECODER_LAYER_TYPES[layer_type]""",
        """        def get_layer(idx: int, prefix: str):
            layer_type = config.layers_block_type[idx]
            layer_class = getattr(self, "decoder_layer_types", ALL_DECODER_LAYER_TYPES)[layer_type]""",
        "qwen3_5.decoder_layer_types_override",
    )
    must_replace(
        p,
        """    def self_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        \"\"\"Full attention forward pass.\"\"\"""",
        """    def _prepare_qkv_gate(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if _is_cuda and self.attn_output_gate:
            q, k, v, gate, _ = self.forward_prepare_cuda_fused(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )
            return q, k, v, gate
        if (_is_hip or _is_xpu or _is_cpu) and self.attn_output_gate:
            return self.forward_prepare_fused_gate(
                positions=positions,
                hidden_states=hidden_states,
            )
        if not _is_npu or not self.attn_output_gate:
            return self.forward_prepare_native(
                positions=positions,
                hidden_states=hidden_states,
            )
        return self.forward_prepare_npu(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )

    def self_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        \"\"\"Full attention forward pass.\"\"\"""",
        "qwen3_5.prepare_qkv_gate",
    )
    patched.append(p)

    # 4. srt/layers/attention/attention_registry.py
    p = overlay / "srt/layers/attention/attention_registry.py"
    must_replace(
        p,
        '@register_attention_backend("cutedsl_mla")',
        '''@register_attention_backend("qsa")
def create_qsa_backend(runner):
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        QwenSparseAttnBackend,
    )

    return QwenSparseAttnBackend(runner)


@register_attention_backend("cutedsl_mla")''',
        "attention_registry.register_qsa",
    )
    must_replace(
        p,
        "            linear_attn_backend = GDNAttnBackend(runner)",
        """            linear_attn_backend = GDNAttnBackend(runner)
            from sglang.srt.layers.attention.qsa.config import is_qwen_qsa

            if is_qwen_qsa(runner.model_config.hf_config):
                from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
                    QwenSparseAttnBackend,
                )

                logger.info("Using QSA for sparse full-attention layers.")
                full_attn_backend = QwenSparseAttnBackend(runner)""",
        "attention_registry.qsa_full_attn",
    )
    patched.append(p)

    # 5. srt/layers/attention/hybrid_linear_attn_backend.py
    p = overlay / "srt/layers/attention/hybrid_linear_attn_backend.py"
    must_replace(
        p,
        "        mamba_cache_indices = self._translate_mamba_indices(mamba_cache_indices)",
        """        mamba_cache_indices = self._translate_mamba_indices(mamba_cache_indices)
        self._qfnmx_mamba_indices = mamba_cache_indices""",
        "hybrid_linear.qfnmx_mamba_indices",
    )
    append_once(
        p,
        "def _qfnmx_forward_state_slots(",
        '''

class _QfnmxStateSlots:
    """Minimum state slots holder for PLE: .working and optional .track."""

    __slots__ = ("working", "track", "ring")

    def __init__(self, working, track=None):
        self.working = working
        self.track = track
        self.ring = None


def _qfnmx_forward_state_slots(self, num_requests, track_ids=None):
    """QFNMX_GRAPHSAFE_SLOTS: persistent buffer + in-place copy for stable address."""
    import torch as _t

    buf = getattr(self, "_qfnmx_slots_buf", None)
    idx = getattr(self, "_qfnmx_mamba_indices", None)
    if idx is None:
        lin = getattr(self, "linear_attn_backend", None)
        idx = getattr(lin, "_qfnmx_mamba_indices", None)
        if idx is None and lin is not None:
            buf = getattr(lin, "_qfnmx_slots_buf", buf)
    if idx is not None and getattr(self, "_qfnmx_slots_buf", None) is None:
        buf = _t.zeros(max(idx.numel(), num_requests), dtype=_t.long, device=idx.device)
        self._qfnmx_slots_buf = buf
    if buf is None:
        dev = (
            "cuda"
            if _t.cuda.is_available()
            else ("musa" if hasattr(_t, "musa") and _t.musa.is_available() else "cpu")
        )
        buf = _t.zeros(max(num_requests, 1), dtype=_t.long, device=dev)
        self._qfnmx_slots_buf = buf
    if idx is not None:
        n = min(buf.numel(), idx.numel())
        buf[:n].copy_(idx[:n].to(dtype=buf.dtype, device=buf.device))
    if buf.numel() < num_requests:
        pad = _t.zeros(num_requests, dtype=buf.dtype, device=buf.device)
        pad[: buf.numel()] = buf
        buf = pad
        self._qfnmx_slots_buf = buf
    working = buf[:num_requests]
    track = track_ids[:num_requests] if track_ids is not None else None
    return _QfnmxStateSlots(working, track)


if not hasattr(HybridLinearAttnBackend, "forward_state_slots"):
    HybridLinearAttnBackend.forward_state_slots = _qfnmx_forward_state_slots
''',
    )
    patched.append(p)

    # 6. srt/mem_cache/memory_pool.py
    p = overlay / "srt/mem_cache/memory_pool.py"
    must_replace(
        p,
        """    def clear_slots(self, indices: torch.Tensor):
        \"\"\"Zero out mamba state at the given pool indices. Must run on forward stream.\"\"\"
        if self._should_fuse_slot_ops():
            from sglang.srt.mem_cache.mamba_slot_fused import fused_clear_conv_slots

            fused_clear_conv_slots(self._conv_slot_desc, indices)
            temporal = self.mamba_cache.temporal
            if temporal.numel() > 0:
                temporal[:, indices] = 0
            return
        if not _is_npu:
            need_size = len(indices)
            for i in range(len(self.mamba_cache.conv)):
                t = self.mamba_cache.conv[i]
                z = torch.zeros(1, dtype=t.dtype, device=t.device).expand(
                    t.shape[0], need_size, *t.shape[2:]
                )
                t[:, indices] = z
            t = self.mamba_cache.temporal
            z = torch.zeros(1, dtype=t.dtype, device=t.device).expand(
                t.shape[0], need_size, *t.shape[2:]
            )
            t[:, indices] = z
        else:
            for i in range(len(self.mamba_cache.conv)):
                t = self.mamba_cache.conv[i]
                t[:, indices] = 0
            t = self.mamba_cache.temporal
            t[:, indices] = 0""",
        """    _slot_siblings = ()

    def register_slot_state(self, state) -> None:
        self._slot_siblings = [*self._slot_siblings, state]

    def _clear_slot_siblings(self, indices) -> None:
        for _sib in self._slot_siblings:
            _reset = getattr(_sib, "reset_slots", None)
            if _reset is not None:
                _reset(indices)
                continue
            _ctx = getattr(_sib, "context", None)
            if _ctx is not None:
                _ctx[indices] = _sib.eos_token_id

    def clear_slots(self, indices: torch.Tensor):
        \"\"\"Zero out mamba state at the given pool indices. Must run on forward stream.\"\"\"
        if self._should_fuse_slot_ops():
            from sglang.srt.mem_cache.mamba_slot_fused import fused_clear_conv_slots

            fused_clear_conv_slots(self._conv_slot_desc, indices)
            temporal = self.mamba_cache.temporal
            if temporal.numel() > 0:
                temporal[:, indices] = 0
            self._clear_slot_siblings(indices)
            return
        if not _is_npu:
            need_size = len(indices)
            for i in range(len(self.mamba_cache.conv)):
                t = self.mamba_cache.conv[i]
                z = torch.zeros(1, dtype=t.dtype, device=t.device).expand(
                    t.shape[0], need_size, *t.shape[2:]
                )
                t[:, indices] = z
            t = self.mamba_cache.temporal
            z = torch.zeros(1, dtype=t.dtype, device=t.device).expand(
                t.shape[0], need_size, *t.shape[2:]
            )
            t[:, indices] = z
        else:
            for i in range(len(self.mamba_cache.conv)):
                t = self.mamba_cache.conv[i]
                t[:, indices] = 0
            t = self.mamba_cache.temporal
            t[:, indices] = 0
        self._clear_slot_siblings(indices)""",
        "memory_pool.mamba_clear_slots",
    )
    must_replace(
        p,
        "class HybridReqToTokenPool(ReqToTokenPool):",
        '''class _QfnmxKVLayerView:
    def __init__(self, pool, layer_id) -> None:
        self.pool = pool
        self.layer_id = layer_id
        self.view = self

    def key(self):
        return self.pool.get_key_buffer(self.layer_id)

    def value(self):
        return self.pool.get_value_buffer(self.layer_id)


class _QfnmxPartView:
    def __init__(self, view, layer_id) -> None:
        self.view = view
        self.view_layer_id = layer_id


class _QfnmxLayerRouter:
    def __init__(self, pool) -> None:
        self._pool = pool
        self._ngram = getattr(pool, "ngram_pool", None)
        self._short_conv = getattr(pool, "short_conv_pool", None)

    def wait_for_part(self, part) -> None:
        return None

    def part_view(self, part):
        from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART

        if part == SHORT_CONV_PART:
            return self._short_conv
        if part == NGRAM_PART:
            return self._ngram
        if self._ngram is not None:
            return self._ngram
        return getattr(self._pool, "ngram_pool", None)

    def read(self, layer_id, part=None):
        from sglang.srt.mem_cache.ple_state_pool import SHORT_CONV_PART

        if part == SHORT_CONV_PART:
            return _QfnmxPartView(self._short_conv, layer_id)
        return _QfnmxKVLayerView(self._pool, layer_id)


class HybridReqToTokenPool(ReqToTokenPool):''',
        "memory_pool.layer_router_classes",
    )
    must_replace(
        p,
        """        mamba_envelope_layout: bool = False,
        enable_linear_replayssm_spec: bool = False,
    ):""",
        """        mamba_envelope_layout: bool = False,
        enable_linear_replayssm_spec: bool = False,
        ple_ngram_size: Optional[int] = None,
        ple_ngram_eos_token_id: Optional[int] = None,
        ngram_context_len: Optional[int] = None,
        ngram_eos_token_id: Optional[int] = None,
        short_conv_layer_ids: Optional[List[int]] = None,
        short_conv_state_shape: Optional[tuple] = None,
    ):""",
        "memory_pool.hybrid_req_pool_sig",
    )
    must_replace(
        p,
        """            mamba_envelope_layout=mamba_envelope_layout,
            enable_linear_replayssm_spec=enable_linear_replayssm_spec,
        )""",
        """            mamba_envelope_layout=mamba_envelope_layout,
            enable_linear_replayssm_spec=enable_linear_replayssm_spec,
        )
        self.ple_window_cache = None
        self._init_ple_side_pools(
            mamba_size=mamba_size,
            mamba_spec_state_size=mamba_spec_state_size,
            cache_params=cache_params,
            device=device,
            enable_memory_saver=enable_memory_saver,
            speculative_num_draft_tokens=speculative_num_draft_tokens,
            ple_ngram_size=ple_ngram_size,
            ple_ngram_eos_token_id=ple_ngram_eos_token_id,
            ngram_context_len=ngram_context_len,
            ngram_eos_token_id=ngram_eos_token_id,
            short_conv_layer_ids=short_conv_layer_ids,
            short_conv_state_shape=short_conv_state_shape,
        )
        self.layer_router = _QfnmxLayerRouter(self)""",
        "memory_pool.hybrid_req_pool_init_ple",
    )
    must_replace(
        p,
        "    def _init_mamba_pool(",
        """    def _init_ple_side_pools(
        self,
        *,
        mamba_size: int,
        mamba_spec_state_size: int,
        cache_params: BaseLinearStateParams,
        device: str,
        enable_memory_saver: bool,
        speculative_num_draft_tokens: Optional[int],
        ple_ngram_size: Optional[int],
        ple_ngram_eos_token_id: Optional[int],
        ngram_context_len: Optional[int],
        ngram_eos_token_id: Optional[int],
        short_conv_layer_ids: Optional[List[int]],
        short_conv_state_shape: Optional[tuple],
    ) -> None:
        import os as _os_ple

        self.short_conv_pool = None
        if short_conv_layer_ids:
            from sglang.srt.mem_cache.ple_state_pool import ShortConvPool

            self.short_conv_pool = ShortConvPool(
                size=mamba_size,
                state_shape=short_conv_state_shape,
                layer_ids=list(short_conv_layer_ids),
                dtype=cache_params.dtype.conv,
                device=device,
                spec_state_size=mamba_spec_state_size,
                enable_memory_saver=enable_memory_saver,
                speculative_num_draft_tokens=speculative_num_draft_tokens,
            )
            if self.short_conv_pool.enabled:
                self.mamba_pool.register_slot_state(self.short_conv_pool)

        self.ngram_pool = None
        if ple_ngram_size is None:
            ple_ngram_size = ngram_context_len or None
        if ple_ngram_size is None:
            _env_n = int(_os_ple.environ.get("QFNMX_PLE_NGRAM_SIZE", "0"))
            ple_ngram_size = _env_n or None
        if ple_ngram_eos_token_id is None:
            ple_ngram_eos_token_id = ngram_eos_token_id
        self.ple_ngram_size = ple_ngram_size
        if ple_ngram_size:
            from sglang.srt.mem_cache.ple_state_pool import NGramPool

            self.ngram_pool = NGramPool(
                size=mamba_size,
                context_len=int(ple_ngram_size) - 1,
                eos_token_id=int(ple_ngram_eos_token_id or 0),
                spec_state_size=mamba_spec_state_size,
                speculative_num_draft_tokens=speculative_num_draft_tokens,
                device=device,
                enable_memory_saver=enable_memory_saver,
            )
            if self.ngram_pool.enabled:
                self.mamba_pool.register_slot_state(self.ngram_pool)

    def _init_mamba_pool(""",
        "memory_pool.init_ple_side_pools_method",
    )
    patched.append(p)

    # 7. srt/mem_cache/kv_cache_configurator.py
    p = overlay / "srt/mem_cache/kv_cache_configurator.py"
    must_replace(
        p,
        "class KVCacheConfigResult(msgspec.Struct, frozen=True, kw_only=True):",
        '''def _qfnmx_hf_get(model_config, name, default=None):
    hf = getattr(model_config, "hf_config", None)
    for obj in (hf, getattr(hf, "text_config", None)):
        if obj is not None:
            val = getattr(obj, name, None)
            if val is not None:
                return val
    try:
        import json as _json
        import os as _os

        path = getattr(model_config, "model_path", None)
        if path and _os.path.isfile(_os.path.join(path, "config.json")):
            with open(_os.path.join(path, "config.json")) as f:
                blob = _json.load(f)

            def _find(node):
                if isinstance(node, dict):
                    if name in node and not isinstance(node[name], (dict, list)):
                        return node[name]
                    for v in node.values():
                        got = _find(v)
                        if got is not None:
                            return got
                elif isinstance(node, list):
                    for v in node:
                        got = _find(v)
                        if got is not None:
                            return got
                return None

            got = _find(blob)
            if got is not None:
                return got
    except Exception:
        pass
    return default


class KVCacheConfigResult(msgspec.Struct, frozen=True, kw_only=True):''',
        "kv_cache_configurator.qfnmx_hf_get",
    )
    must_replace(
        p,
        "    def _build_hybrid_req_pool(",
        '''    def _qfnmx_ple_pool_kwargs(self) -> dict:
        from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig

        cfg = self.mambaish_config
        if not isinstance(cfg, Qwen4ExpTextConfig):
            cfg = getattr(cfg, "text_config", cfg)
        if not isinstance(cfg, Qwen4ExpTextConfig):
            return {}
        try:
            short_ids = [
                i
                for i in cfg.short_conv_layer_ids
                if self.layer_info.start_layer <= i < self.layer_info.end_layer
            ]
        except Exception:
            short_ids = []
        return {
            "short_conv_layer_ids": short_ids,
            "short_conv_state_shape": (
                cfg.short_conv_state_shape if short_ids else None
            ),
            "ngram_context_len": cfg.ngram_context_len if short_ids else 0,
            "ngram_eos_token_id": int(cfg.eos_token_id),
        }

    def _build_hybrid_req_pool(''',
        "kv_cache_configurator.ple_pool_kwargs_method",
    )
    must_replace(
        p,
        "        req_to_token_pool = HybridReqToTokenPool(\n",
        """        req_to_token_pool = HybridReqToTokenPool(
            **self._qfnmx_ple_pool_kwargs(),
            ple_ngram_size=_qfnmx_hf_get(self.model_config, "ngram_size"),
            ple_ngram_eos_token_id=_qfnmx_hf_get(self.model_config, "eos_token_id"),
""",
        "kv_cache_configurator.hybrid_req_pool_call",
    )
    must_replace(
        p,
        """        token_to_kv_pool = HybridLinearKVPool(
            page_size=self.pool_page_size,
            size=max_total_num_tokens,
            dtype=self.kv_cache_dtype,
            head_num=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            # if draft worker, we only need 1 attention layer's kv pool
            full_attention_layer_ids=full_attention_layer_ids,
            device=self.device,
            mamba_pool=req_to_token_pool.mamba_pool,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            enable_kv_cache_copy=(get_spec().speculative_algorithm is not None),
            use_mla=self.use_mla_backend,
            start_layer=self.layer_info.start_layer,
            full_kv_pool_class=full_pool_class,
            quant_method=quant_method,
            post_capture_active=self.post_capture_kv_active and quant_method is None,
            **extra_args,
        )
        return token_to_kv_pool""",
        """        from sglang.srt.layers.attention.qsa.config import parse_qsa_profile

        _qsa_profile = parse_qsa_profile(self.model_config.hf_config)
        if _qsa_profile is None:
            _pool_cls = HybridLinearKVPool
            _qsa_extra = {}
        else:
            from sglang.srt.mem_cache.qsa_kv_pool import (
                QSATokenToKVPool,
                resolve_qsa_indexer_dtype,
            )

            _pool_cls = QSATokenToKVPool
            _qsa_extra = dict(
                qsa_index_kv_heads=_qsa_profile.kv_heads,
                qsa_index_head_dim=_qsa_profile.head_dim,
                qsa_compress_ratio=_qsa_profile.compress_ratio,
                qsa_token_topk=_qsa_profile.budget,
                num_request_slots=req_to_token_pool.req_to_token.shape[0],
                qsa_indexer_dtype=resolve_qsa_indexer_dtype("auto"),
            )
        token_to_kv_pool = _pool_cls(
            page_size=self.pool_page_size,
            size=max_total_num_tokens,
            dtype=self.kv_cache_dtype,
            head_num=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            # if draft worker, we only need 1 attention layer's kv pool
            full_attention_layer_ids=full_attention_layer_ids,
            device=self.device,
            mamba_pool=req_to_token_pool.mamba_pool,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            enable_kv_cache_copy=(get_spec().speculative_algorithm is not None),
            **({} if _qsa_profile is not None else {"use_mla": self.use_mla_backend}),
            start_layer=self.layer_info.start_layer,
            full_kv_pool_class=full_pool_class,
            quant_method=quant_method,
            post_capture_active=self.post_capture_kv_active and quant_method is None,
            **_qsa_extra,
            **extra_args,
        )
        _router = getattr(req_to_token_pool, "layer_router", None)
        if _router is not None:
            _router._kv_pool = token_to_kv_pool
            _router._pool = token_to_kv_pool
            token_to_kv_pool.layer_router = _router
        return token_to_kv_pool""",
        "kv_cache_configurator.qsa_kv_pool_and_router",
    )
    patched.append(p)

    # 8. srt/server_args.py
    p = overlay / "srt/server_args.py"
    must_replace(
        p,
        "    uses_mamba_radix_cache: A[",
        """    ple_offload_embedding: A[
        bool,
        "Offload Qwen4 PLE n-gram embedding tables from GPU HBM (pinned or checkpoint safetensors mmap).",
        NS("exec"),
    ] = False
    ple_offload_backend: A[
        str,
        Arg(
            help="PLE offload backend: auto, pinned, file, or safetensors.",
            choices=["auto", "pinned", "file", "safetensors"],
        ),
        NS("exec"),
    ] = "auto"
    ple_offload_dir: A[
        Optional[str],
        "Directory containing PLE offload table files or safetensors shards.",
        NS("exec"),
    ] = None
    uses_mamba_radix_cache: A[""",
        "server_args.ple_offload_fields",
    )
    must_replace(
        p,
        """    LANGUAGE_MODEL_ONLY_ARCHITECTURES = (
        "MuseGlimmerForConditionalGeneration",""",
        """    LANGUAGE_MODEL_ONLY_ARCHITECTURES = (
        "MuseGlimmerForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",""",
        "server_args.language_model_only_qwen4",
    )
    must_replace(
        p,
        """    enable_fp32_lm_head: A[
        bool, "If set, the LM head outputs (logits) are in FP32.", NS("exec.features")
    ] = False""",
        """    enable_fp32_lm_head: A[
        bool, "If set, the LM head outputs (logits) are in FP32.", NS("exec.features")
    ] = False
    enable_fp8_hc_mix: A[bool, Arg(no_cli=True), NS("exec.features")] = False
    enable_fp8_shared_expert: A[bool, Arg(no_cli=True), NS("exec.features")] = False
    enable_nvfp4_draft_lm_head: A[bool, Arg(no_cli=True), NS("exec.features")] = False
    lm_head_dtype: A[str, Arg(no_cli=True), NS("exec.features")] = "bf16\"""",
        "server_args.qwen4_exec_features",
    )
    old_cache = (
        "    enable_cache_report: A[\n"
        "        bool,\n"
        '        "Return number of cached tokens in usage.prompt_tokens_details for each openai request.",\n'
        "    ] = False"
    )
    new_cache = (
        "    enable_cache_report: A[\n"
        "        bool,\n"
        "        Arg(\n"
        '            help="Return number of cached tokens in usage.prompt_tokens_details for each openai request (enabled by default in xiaotu-sglang; pass --no-enable-cache-report to disable).",\n'
        "            action=argparse.BooleanOptionalAction,\n"
        "        ),\n"
        "    ] = True"
    )
    cur_sa = p.read_text(encoding="utf-8")
    if old_cache in cur_sa:
        cur_sa = cur_sa.replace(old_cache, new_cache, 1)
    old_sleep = (
        '    sleep_on_idle: A[bool, "Reduce CPU usage when sglang is idle."] = False'
    )
    new_sleep = (
        "    sleep_on_idle: A[\n"
        "        bool,\n"
        "        Arg(\n"
        '            help="Reduce CPU usage when sglang is idle (enabled by default in xiaotu-sglang; pass --no-sleep-on-idle to disable).",\n'
        "            action=argparse.BooleanOptionalAction,\n"
        "        ),\n"
        "    ] = True"
    )
    if old_sleep in cur_sa:
        cur_sa = cur_sa.replace(old_sleep, new_sleep, 1)
    p.write_text(cur_sa, encoding="utf-8")
    must_replace(
        p,
        """    enable_quant_communications: A[
        Optional[bool],
        "Enable INT8 quantization of TP communications (limited support).",
        NS("exec.comm"),
    ] = False""",
        """    enable_quant_communications: A[
        Optional[bool],
        "Enable INT8 quantization of TP communications (limited support).",
        NS("exec.comm"),
    ] = False
    boundary_reduction: A[str, Arg(no_cli=True), NS("exec.comm")] = "ar\"""",
        "server_args.qwen4_exec_comm",
    )
    patched.append(p)

    # 9. srt/arg_groups/overrides.py
    p = overlay / "srt/arg_groups/overrides.py"
    must_replace(
        p,
        """@_register_for(
    "Qwen3NextForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
    "InternS2PreviewForConditionalGeneration",
    "InternS2MobiusForConditionalGeneration",
    "Qwen3_5ForConditionalGeneration",
)
def _qwen3_5_hybrid_overrides""",
        """@_register_for(
    "Qwen4ExpForConditionalGeneration",
    "Qwen4MoeForConditionalGeneration",
)
def _qwen4_exp_overrides(server_args: Any, hf_config: Any) -> dict:
    overrides: Dict[str, Any] = {}
    if getattr(server_args, "page_size", None) is None:
        text_cfg = getattr(hf_config, "text_config", hf_config)
        ratio = int(getattr(text_cfg, "indexer_compress_ratio", 4) or 4)
        overrides["page_size"] = max(16, ((16 + ratio - 1) // ratio) * ratio)
    return overrides


@_register_for(
    "Qwen3NextForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
    "InternS2PreviewForConditionalGeneration",
    "InternS2MobiusForConditionalGeneration",
    "Qwen3_5ForConditionalGeneration",
)
def _qwen3_5_hybrid_overrides""",
        "overrides.qwen4_register",
    )
    must_replace(
        p,
        """_MAMBA_RADIX_CACHE_ARCHS = frozenset(
    {""",
        """_MAMBA_RADIX_CACHE_ARCHS = frozenset(
    {
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",""",
        "overrides.mamba_radix_archs",
    )
    must_replace(
        p,
        """_MAMBA_EXTRA_BUFFER_ARCHS = frozenset(
    {""",
        """_MAMBA_EXTRA_BUFFER_ARCHS = frozenset(
    {
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",""",
        "overrides.mamba_extra_buffer_archs",
    )
    patched.append(p)

    # 10. srt/model_executor/model_runner_components/load_model_utils.py
    p = overlay / "srt/model_executor/model_runner_components/load_model_utils.py"
    must_replace(
        p,
        "        device_config = DeviceConfig(device, gpu_id)\n",
        """        device_config = DeviceConfig(device, gpu_id)
        if getattr(server_args, "ple_offload_embedding", False):
            _backend = getattr(server_args, "ple_offload_backend", "auto") or "auto"
            if _backend == "auto":
                from sglang.srt.utils.common import is_musa as _is_musa_fn
                if _is_musa_fn():
                    from sglang.srt.hardware_backend.musa.musa_arch import get_musa_arch_profile
                    _backend = get_musa_arch_profile().default_ple_offload_backend
                else:
                    _backend = "pinned"
            _dir = getattr(server_args, "ple_offload_dir", None)
            if not _dir and _backend == "safetensors":
                _dir = getattr(model_config, "model_path", None) or getattr(server_args, "model_path", None)
            for _cfg in (
                getattr(model_config, "hf_config", None),
                getattr(model_config, "hf_text_config", None),
                getattr(getattr(model_config, "hf_config", None), "text_config", None),
            ):
                if _cfg is not None:
                    setattr(_cfg, "ple_offload_embedding", True)
                    setattr(_cfg, "ple_offload_backend", _backend)
                    setattr(_cfg, "ple_offload_dir", _dir)
""",
        "load_model_utils.ple_offload_attach",
    )
    patched.append(p)

    # 11. srt/layers/quantization/modelopt_quant.py (keep vendor deps intact; add config_groups + MUSA NVFP4 MoE)
    p = overlay / "srt/layers/quantization/modelopt_quant.py"
    must_replace(
        p,
        """import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import regex as re
import torch""",
        """import ctypes
import logging
import os
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import regex as re
import torch
import torch.nn.functional as F""",
        "modelopt_quant.top_imports",
    )
    must_replace(
        p,
        """from sglang.srt.utils.common import (
    get_device_capability,
    is_cuda,""",
        """from sglang.srt.utils.common import (
    get_device_capability,
    is_cuda,
    is_musa,""",
        "modelopt_quant.is_musa_import",
    )
    must_replace(
        p,
        """        if quant_algo != "MIXED_PRECISION":
            raise ValueError(
                "ModelOptMixedPrecisionConfig only supports MIXED_PRECISION checkpoints."
            )
        if not quantized_layers:
            raise ValueError(
                "MIXED_PRECISION quantization requires a non-empty quantized_layers map."
            )""",
        """        exclude_modules = list(exclude_modules or [])
        if quant_algo != "MIXED_PRECISION":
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
                for target in grp.get("targets") or []:
                    if isinstance(target, str):
                        synthesized[target] = dict(entry)
            quantized_layers = synthesized
        if not quantized_layers:
            raise ValueError(
                "MIXED_PRECISION quantization requires a non-empty quantized_layers map."
            )""",
        "modelopt_quant.mixed_config_groups",
    )
    must_replace(
        p,
        """        elif prefix.startswith("model.language_model."):
            candidates.append(
                "language_model.model." + prefix[len("model.language_model.") :]
            )

        return tuple(dict.fromkeys(candidates))""",
        """        elif prefix.startswith("model.language_model."):
            candidates.append(
                "language_model.model." + prefix[len("model.language_model.") :]
            )
            candidates.append("model." + prefix[len("model.language_model.") :])
        elif prefix.startswith("model."):
            candidates.append("model.language_model." + prefix[len("model.") :])

        return tuple(dict.fromkeys(candidates))

    def resolve_quant_algo(self, prefix: str) -> Optional[str]:
        return self._resolve_quant_algo(prefix)""",
        "modelopt_quant.resolve_quant_algo",
    )
    must_replace(
        p,
        """class ModelOptNvFp4FusedMoEMethod(FusedMoEMethodBase):""",
        """_MUSA_NVFP4_MOE_STATE: Dict[str, Any] = {
    "lib": None,
    "act_buf": {},
    "w13_scratch": {},
    "w2_scratch": {},
}


def _get_musa_nvfp4_moe_lib():
    lib = _MUSA_NVFP4_MOE_STATE["lib"]
    if lib is None:
        from sglang.srt.hardware_backend.musa.musa_arch import resolve_musa_so

        so_path = resolve_musa_so("libmusa_nvfp4_moe.so")
        if not so_path:
            raise RuntimeError(
                "libmusa_nvfp4_moe.so not found via resolve_musa_so; build with build_musa_so.sh"
            )
        lib = ctypes.CDLL(so_path)
        lib.musa_nvfp4_moe_forward.argtypes = [ctypes.c_uint64] * 12 + [ctypes.c_int] * 6
        lib.musa_nvfp4_moe_forward.restype = ctypes.c_int
        lib.musa_nvfp4_dequant_mat.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_float,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.musa_nvfp4_dequant_mat.restype = ctypes.c_int
        _MUSA_NVFP4_MOE_STATE["lib"] = lib
    return lib


class ModelOptNvFp4FusedMoEMethod(FusedMoEMethodBase):""",
        "modelopt_quant.musa_moe_state",
    )
    must_replace(
        p,
        """    def __init__(self, quant_config: ModelOptFp4Config):
        self.quant_config = quant_config
        moe_runner_backend = get_moe_runner_backend()
        if moe_runner_backend.is_auto() and is_cuda():
            capability = get_device_capability()
            use_marlin_fallback = (8, 0) <= capability < (10, 0)
        else:
            use_marlin_fallback = moe_runner_backend.is_marlin()
        if not is_blackwell_supported() and not use_marlin_fallback:
            raise ValueError(
                "Current platform does not support NVFP4"
                " quantization with the selected MoE backend. Please use "
                "Blackwell and above, or use moe_runner_backend=marlin on SM80+."
            )
        self.enable_flashinfer_trtllm_moe = (
            get_moe_runner_backend().is_flashinfer_trtllm()
            or get_moe_runner_backend().is_flashinfer_trtllm_routed()
        )
        self._cache_permute_indices = {}""",
        """    def __init__(self, quant_config: ModelOptFp4Config):
        self.quant_config = quant_config
        self._use_musa_nvfp4 = is_musa()
        moe_runner_backend = get_moe_runner_backend()
        if moe_runner_backend.is_auto() and is_cuda():
            capability = get_device_capability()
            use_marlin_fallback = (8, 0) <= capability < (10, 0)
        else:
            use_marlin_fallback = moe_runner_backend.is_marlin()
        if (
            not is_blackwell_supported()
            and not use_marlin_fallback
            and not self._use_musa_nvfp4
        ):
            raise ValueError(
                "Current platform does not support NVFP4"
                " quantization with the selected MoE backend. Please use "
                "Blackwell and above, or use moe_runner_backend=marlin on SM80+."
            )
        if self._use_musa_nvfp4:
            self.enable_flashinfer_trtllm_moe = False
        else:
            self.enable_flashinfer_trtllm_moe = (
                get_moe_runner_backend().is_flashinfer_trtllm()
                or get_moe_runner_backend().is_flashinfer_trtllm_routed()
            )
        self._cache_permute_indices = {}""",
        "modelopt_quant.fused_moe_init",
    )
    must_replace(
        p,
        """        weight_dtype = torch.uint8
        weight_scale_dtype = torch.float8_e4m3fn
        weight_loader = self.prepare_weight_loader(
            layer, extra_weight_attrs.get("weight_loader")
        )""",
        """        weight_dtype = torch.uint8
        weight_scale_dtype = (
            torch.uint8 if self._use_musa_nvfp4 else torch.float8_e4m3fn
        )
        weight_loader = self.prepare_weight_loader(
            layer, extra_weight_attrs.get("weight_loader")
        )
        scale_weight_loader = weight_loader
        if self._use_musa_nvfp4:
            def _musa_scale_weight_loader(param, loaded_weight, *args, **kwargs):
                if loaded_weight.dtype == torch.float8_e4m3fn and param.dtype == torch.uint8:
                    loaded_weight = loaded_weight.view(torch.uint8)
                elif param.dtype == torch.uint8 and loaded_weight.dtype != torch.uint8:
                    loaded_weight = loaded_weight.to(torch.float8_e4m3fn).view(torch.uint8)
                return weight_loader(param, loaded_weight, *args, **kwargs)

            scale_weight_loader = _musa_scale_weight_loader""",
        "modelopt_quant.create_weights_scale_loader",
    )
    must_replace(
        p,
        """        # GEMM 1
        num_shards = 2 if layer.moe_runner_config.is_gated else 1""",
        """        # GEMM 1
        num_shards = 2 if layer.moe_runner_config.is_gated else 1
        if self._use_musa_nvfp4 and os.environ.get("XIAOTU_EXPERT_PAGING", "0") == "1":
            import re as _re_pg
            from sglang.srt.layers.moe.nvfp4_expert_pager import create_paged_expert_cache

            _lid = getattr(layer, "layer_id", -1)
            if not isinstance(_lid, int) or _lid < 0:
                _m_lid = _re_pg.search(r"\\.layers\\.(\\d+)\\.", getattr(layer, "layer_name", "") or "")
                _lid = int(_m_lid.group(1)) if _m_lid else 0
            layer._nvfp4_paged_cache = create_paged_expert_cache(
                layer_id=_lid,
                num_experts=int(layer.num_local_experts),
                hidden_size=int(hidden_size),
                intermediate_size=int(intermediate_size_per_partition),
                device=torch.empty(0).device,
            )
            _noop_loader = lambda *a, **kw: None
            _ph_dev = torch.empty(0).device
            layer.register_parameter(
                "w13_weight",
                ModelWeightParameter(
                    data=torch.empty((1, 1, 1), dtype=weight_dtype, device=_ph_dev),
                    input_dim=1,
                    output_dim=2,
                    weight_loader=_noop_loader,
                ),
            )
            layer.register_parameter(
                "w2_weight",
                ModelWeightParameter(
                    data=torch.empty((1, 1, 1), dtype=weight_dtype, device=_ph_dev),
                    input_dim=1,
                    output_dim=2,
                    weight_loader=_noop_loader,
                ),
            )
            layer.register_parameter(
                "w13_weight_scale",
                ModelWeightParameter(
                    data=torch.empty((1, 1, 1), dtype=weight_scale_dtype, device=_ph_dev),
                    input_dim=1,
                    output_dim=2,
                    weight_loader=_noop_loader,
                ),
            )
            layer.register_parameter(
                "w2_weight_scale",
                ModelWeightParameter(
                    data=torch.empty((1, 1, 1), dtype=weight_scale_dtype, device=_ph_dev),
                    input_dim=1,
                    output_dim=2,
                    weight_loader=_noop_loader,
                ),
            )
            layer.w13_blockscale_swizzled = None
            layer.w2_blockscale_swizzled = None
            layer.register_parameter(
                "w13_weight_scale_2",
                PerTensorScaleParameter(
                    data=torch.empty((1, num_shards), dtype=torch.float32, device=_ph_dev),
                    weight_loader=_noop_loader,
                ),
            )
            layer.register_parameter(
                "w2_weight_scale_2",
                PerTensorScaleParameter(
                    data=torch.empty((1,), dtype=torch.float32, device=_ph_dev),
                    weight_loader=_noop_loader,
                ),
            )
            layer.register_parameter(
                "w13_input_scale",
                PerTensorScaleParameter(
                    data=torch.ones((1, num_shards), dtype=torch.float32, device=_ph_dev),
                    weight_loader=_noop_loader,
                ),
            )
            layer.register_parameter(
                "w2_input_scale",
                PerTensorScaleParameter(
                    data=torch.ones((1,), dtype=torch.float32, device=_ph_dev),
                    weight_loader=_noop_loader,
                ),
            )
            return""",
        "modelopt_quant.paged_create_weights",
    )
    must_replace(
        p,
        """        w13_weight_scale = ModelWeightParameter(
            data=torch.empty(
                layer.num_local_experts,
                num_shards * intermediate_size_per_partition,
                hidden_size // self.quant_config.group_size,
                dtype=weight_scale_dtype,
            ),
            input_dim=1,
            output_dim=2,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)

        # TRTLLM replaces blockscale_swizzled with an alias to weight_scale
        # during process_weights_after_loading, so skip the expensive
        # swizzle+allocate here to avoid GPU memory fragmentation
        if self.enable_flashinfer_trtllm_moe:
            layer.w13_blockscale_swizzled = None
        else:
            layer.w13_blockscale_swizzled = Parameter(
                swizzle_blockscale(layer.w13_weight_scale), requires_grad=False
            )

        w2_weight_scale = ModelWeightParameter(
            data=torch.empty(
                layer.num_local_experts,
                hidden_size,
                intermediate_size_per_partition // self.quant_config.group_size,
                dtype=weight_scale_dtype,
            ),
            input_dim=1,
            output_dim=2,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

        if self.enable_flashinfer_trtllm_moe:
            layer.w2_blockscale_swizzled = None
        else:
            layer.w2_blockscale_swizzled = Parameter(
                swizzle_blockscale(layer.w2_weight_scale), requires_grad=False
            )""",
        """        w13_weight_scale = ModelWeightParameter(
            data=torch.empty(
                layer.num_local_experts,
                num_shards * intermediate_size_per_partition,
                hidden_size // self.quant_config.group_size,
                dtype=weight_scale_dtype,
            ),
            input_dim=1,
            output_dim=2,
            weight_loader=scale_weight_loader,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)

        if self._use_musa_nvfp4 or self.enable_flashinfer_trtllm_moe:
            layer.w13_blockscale_swizzled = None
        else:
            layer.w13_blockscale_swizzled = Parameter(
                swizzle_blockscale(layer.w13_weight_scale), requires_grad=False
            )

        w2_weight_scale = ModelWeightParameter(
            data=torch.empty(
                layer.num_local_experts,
                hidden_size,
                intermediate_size_per_partition // self.quant_config.group_size,
                dtype=weight_scale_dtype,
            ),
            input_dim=1,
            output_dim=2,
            weight_loader=scale_weight_loader,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

        if self._use_musa_nvfp4 or self.enable_flashinfer_trtllm_moe:
            layer.w2_blockscale_swizzled = None
        else:
            layer.w2_blockscale_swizzled = Parameter(
                swizzle_blockscale(layer.w2_weight_scale), requires_grad=False
            )""",
        "modelopt_quant.create_weights_scales_and_swizzle",
    )
    must_replace(
        p,
        """            layer._w13_deinterleaved = True

        # GEMM1 scale processing is deferred until the input scale is known;""",
        """            layer._w13_deinterleaved = True

        if self._use_musa_nvfp4:
            if getattr(layer, "_nvfp4_paged_cache", None) is not None:
                return
            layer.w13_weight.data = layer.w13_weight.data.contiguous()
            layer.w2_weight.data = layer.w2_weight.data.contiguous()
            w13_sc = layer.w13_weight_scale.data
            if w13_sc.dtype != torch.uint8:
                w13_sc = w13_sc.view(torch.uint8)
            layer.w13_weight_scale.data = w13_sc.contiguous()
            w2_sc = layer.w2_weight_scale.data
            if w2_sc.dtype != torch.uint8:
                w2_sc = w2_sc.view(torch.uint8)
            layer.w2_weight_scale.data = w2_sc.contiguous()
            gs13 = layer.w13_weight_scale_2.data.to(torch.float32)
            if gs13.dim() == 1:
                gs13 = gs13.unsqueeze(-1).expand(-1, 2).contiguous()
            elif gs13.dim() == 2 and gs13.shape[1] == 1:
                gs13 = gs13.expand(-1, 2).contiguous()
            layer.w13_weight_scale_2.data = gs13.contiguous()
            layer.w2_weight_scale_2.data = (
                layer.w2_weight_scale_2.data.to(torch.float32).reshape(-1).contiguous()
            )
            layer._musa_gs13_list = layer.w13_weight_scale_2.data.detach().cpu().tolist()
            layer._musa_gs2_list = layer.w2_weight_scale_2.data.detach().cpu().tolist()
            return

        # GEMM1 scale processing is deferred until the input scale is known;""",
        "modelopt_quant.process_weights_musa",
    )
    must_replace(
        p,
        """    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        moe_runner_backend = get_moe_runner_backend()

        if moe_runner_backend.is_auto():""",
        """    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        if self._use_musa_nvfp4:
            self._moe_runner_backend = MoeRunnerBackend.TRITON
            self.runner = None
            return
        moe_runner_backend = get_moe_runner_backend()

        if moe_runner_backend.is_auto():""",
        "modelopt_quant.create_moe_runner",
    )
    must_replace(
        p,
        """    def apply(
        self,
        layer: FusedMoE,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:

        # Note: dispatch_output may be a DeepEPLLDispatchOutput (no topk_output""",
        """    def _apply_musa_nvfp4(
        self,
        layer: FusedMoE,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        if x.numel() == 0 or x.shape[0] == 0:
            return StandardCombineInput(hidden_states=torch.empty_like(x))

        if x.dtype != torch.bfloat16 or not x.is_contiguous():
            x = x.to(torch.bfloat16).contiguous()

        topk_output = dispatch_output.topk_output
        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights
        if topk_ids.dtype not in (torch.int32, torch.int64):
            topk_ids = topk_ids.to(torch.int32)
        if not topk_ids.is_contiguous():
            topk_ids = topk_ids.contiguous()
        if topk_weights.dtype not in (torch.float32, torch.bfloat16):
            topk_weights = topk_weights.to(torch.float32)
        if not topk_weights.is_contiguous():
            topk_weights = topk_weights.contiguous()

        if (
            not getattr(layer, "should_fuse_routed_scaling_factor_in_topk", True)
            and (getattr(layer, "routed_scaling_factor", 1.0) or 1.0) != 1.0
        ):
            topk_weights = (topk_weights * float(layer.routed_scaling_factor)).contiguous()

        M, H = int(x.shape[0]), int(x.shape[1])
        I = int(layer.intermediate_size_per_partition)
        topk = int(topk_ids.shape[1])
        E = int(layer.w13_weight.shape[0])

        w13_u8 = layer.w13_weight.data
        s13_u8 = layer.w13_weight_scale.data
        gs13_d = layer.w13_weight_scale_2.data
        w2_u8 = layer.w2_weight.data
        s2_u8 = layer.w2_weight_scale.data
        gs2_d = layer.w2_weight_scale_2.data

        lib = _get_musa_nvfp4_moe_lib()
        cur_s = torch.musa.current_stream(x.device)
        stream_ptr = int(getattr(cur_s, "musa_stream", getattr(cur_s, "cuda_stream", 0)))

        _paged_cache = getattr(layer, "_nvfp4_paged_cache", None)
        if _paged_cache is not None:
            def _run_paged(_x, _ids, _wts):
                return _paged_cache.apply_musa_nvfp4(
                    _x, _ids, _wts, lib, stream_ptr, _MUSA_NVFP4_MOE_STATE
                )

            try:
                from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
                    eager_on_graph,
                    is_in_breakable_cuda_graph,
                )

                if is_in_breakable_cuda_graph():
                    _run_paged = eager_on_graph(
                        enable=True,
                        capture_stub=lambda _x, _ids, _wts: torch.zeros_like(_x),
                    )(_run_paged)
            except Exception:
                pass
            out = _run_paged(x, topk_ids, topk_weights)
            return StandardCombineInput(hidden_states=out)

        if M <= 16:
            buf_key = (x.device, I)
            act_buf = _MUSA_NVFP4_MOE_STATE["act_buf"].get(buf_key)
            need_rows = max(M * topk, 16 * topk)
            if act_buf is None or act_buf.shape[0] < need_rows:
                act_buf = torch.empty((need_rows, I), dtype=torch.float32, device=x.device)
                _MUSA_NVFP4_MOE_STATE["act_buf"][buf_key] = act_buf
            out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
            rc = lib.musa_nvfp4_moe_forward(
                stream_ptr,
                x.data_ptr(),
                w13_u8.data_ptr(),
                s13_u8.data_ptr(),
                gs13_d.data_ptr(),
                w2_u8.data_ptr(),
                s2_u8.data_ptr(),
                gs2_d.data_ptr(),
                topk_ids.data_ptr(),
                topk_weights.data_ptr(),
                act_buf.data_ptr(),
                out.data_ptr(),
                M,
                H,
                I,
                topk,
                1 if topk_ids.dtype == torch.int64 else 0,
                1 if topk_weights.dtype == torch.bfloat16 else 0,
            )
            if rc != 0:
                raise RuntimeError(f"musa_nvfp4_moe_forward failed rc={rc}")
            return StandardCombineInput(hidden_states=out)

        sc_key = (x.device, H, I)
        w13_bf16 = _MUSA_NVFP4_MOE_STATE["w13_scratch"].get(sc_key)
        if w13_bf16 is None:
            w13_bf16 = torch.empty((2 * I, H), dtype=torch.bfloat16, device=x.device)
            _MUSA_NVFP4_MOE_STATE["w13_scratch"][sc_key] = w13_bf16
        w2_bf16 = _MUSA_NVFP4_MOE_STATE["w2_scratch"].get(sc_key)
        if w2_bf16 is None:
            w2_bf16 = torch.empty((H, I), dtype=torch.bfloat16, device=x.device)
            _MUSA_NVFP4_MOE_STATE["w2_scratch"][sc_key] = w2_bf16

        gs13_list = getattr(layer, "_musa_gs13_list", None)
        if gs13_list is None:
            gs13_list = gs13_d.detach().cpu().tolist()
            layer._musa_gs13_list = gs13_list
        gs2_list = getattr(layer, "_musa_gs2_list", None)
        if gs2_list is None:
            gs2_list = gs2_d.detach().cpu().tolist()
            layer._musa_gs2_list = gs2_list

        out = torch.zeros((M, H), dtype=torch.bfloat16, device=x.device)
        flat_ids = topk_ids.reshape(-1)
        flat_wts = topk_weights.reshape(-1)
        order = torch.argsort(flat_ids, stable=False)
        sorted_ids = flat_ids[order]
        uniq_e, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
        tok_order = torch.div(order, topk, rounding_mode="floor")
        wt_sorted = flat_wts[order]

        off = 0
        for e, cnt in zip(uniq_e.tolist(), counts.tolist()):
            slot_tok = tok_order[off : off + cnt]
            slot_wt = wt_sorted[off : off + cnt]
            off += cnt
            if e < 0 or e >= E or cnt == 0:
                continue
            rc1 = lib.musa_nvfp4_dequant_mat(
                stream_ptr,
                w13_u8[e, :I].data_ptr(),
                s13_u8[e, :I].data_ptr(),
                float(gs13_list[e][0]),
                w13_bf16[:I].data_ptr(),
                I,
                H,
            )
            rc2 = lib.musa_nvfp4_dequant_mat(
                stream_ptr,
                w13_u8[e, I:].data_ptr(),
                s13_u8[e, I:].data_ptr(),
                float(gs13_list[e][1]),
                w13_bf16[I:].data_ptr(),
                I,
                H,
            )
            rc3 = lib.musa_nvfp4_dequant_mat(
                stream_ptr,
                w2_u8[e].data_ptr(),
                s2_u8[e].data_ptr(),
                float(gs2_list[e]),
                w2_bf16.data_ptr(),
                H,
                I,
            )
            if rc1 != 0 or rc2 != 0 or rc3 != 0:
                raise RuntimeError(f"musa_nvfp4_dequant_mat failed rc=({rc1}, {rc2}, {rc3})")
            x_e = x[slot_tok]
            gu = torch.mm(x_e, w13_bf16.t())
            act = F.silu(gu[:, :I]) * gu[:, I:]
            y_e = torch.mm(act, w2_bf16.t()) * slot_wt.unsqueeze(-1).to(torch.bfloat16)
            out.index_add_(0, slot_tok, y_e)

        return StandardCombineInput(hidden_states=out)

    def apply(
        self,
        layer: FusedMoE,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        if self._use_musa_nvfp4:
            activation = self.moe_runner_config.activation
            if activation != "silu" or not layer.moe_runner_config.is_gated:
                raise ValueError(
                    f"MUSA NVFP4 MoE currently supports gated SiLU only, got {activation=}, is_gated={layer.moe_runner_config.is_gated}"
                )
            return self._apply_musa_nvfp4(layer, dispatch_output)

        # Note: dispatch_output may be a DeepEPLLDispatchOutput (no topk_output""",
        "modelopt_quant.apply_musa",
    )
    patched.append(p)

    # 12. srt/layers/attention/linear/gdn_backend.py
    p = overlay / "srt/layers/attention/linear/gdn_backend.py"
    append_once(
        p,
        "# === XIAOTU_GDN_STATE_TRACKING ===",
        """

# === XIAOTU_GDN_STATE_TRACKING ===
if not hasattr(GDNAttnBackend, "state_tracking_indices"):
    GDNAttnBackend.state_tracking_indices = property(lambda self: None)
""",
    )
    patched.append(p)

    # 13. srt/managers/multimodal_processor.py
    p = overlay / "srt/managers/multimodal_processor.py"
    must_replace(
        p,
        "    processor_cls = get_mm_processor_cls(hf_config, server_args, model_config)\n",
        """    _archs = getattr(hf_config, "architectures", None) or []
    if any(str(a).startswith(("Qwen4Exp", "Qwen4Moe")) for a in _archs):
        return None
    processor_cls = get_mm_processor_cls(hf_config, server_args, model_config)
""",
        "multimodal_processor.qwen4_text_only",
    )
    patched.append(p)

    # 14. srt/disaggregation/utils.py
    p = overlay / "srt/disaggregation/utils.py"
    must_replace(
        p,
        """def get_dsa_seed_metadata_dim(hf_config) -> int:
    \"\"\"Return the model-defined PD seed width, independent of local spec mode.\"\"\"
    if not getattr(hf_config, "index_share_for_mtp_iteration", False):
        return 0
    return get_dsa_index_topk(hf_config)""",
        """def get_dsa_seed_metadata_dim(hf_config) -> int:
    \"\"\"Return the model-defined PD seed width, independent of local spec mode.\"\"\"
    if not getattr(hf_config, "index_share_for_mtp_iteration", False):
        return 0
    try:
        from sglang.srt.configs.model_config import is_deepseek_dsa

        if not is_deepseek_dsa(hf_config):
            return 0
    except Exception:
        pass
    return get_dsa_index_topk(hf_config)""",
        "disaggregation_utils.qwen4_dsa_guard",
    )
    patched.append(p)

    # 15. srt/models/qwen2_moe.py
    p = overlay / "srt/models/qwen2_moe.py"
    must_replace(
        p,
        """    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
        moe_epilogue: Optional[MusaMoeEpilogueState] = None,
    ) -> torch.Tensor:""",
        """    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
        moe_epilogue: Optional[MusaMoeEpilogueState] = None,
        defer_finalize: bool = False,
    ) -> torch.Tensor:""",
        "qwen2_moe.forward_defer_finalize_sig",
    )
    must_replace(
        p,
        """        if (
            self.tp_size > 1
            and not should_skip_post_experts_all_reduce(""",
        """        if (
            not defer_finalize
            and self.tp_size > 1
            and not should_skip_post_experts_all_reduce(""",
        "qwen2_moe.forward_defer_finalize_guard",
    )
    patched.append(p)

    # 16. srt/model_loader/weight_utils.py (skip routed experts during checkpoint load when XIAOTU_EXPERT_PAGING=1)
    p = overlay / "srt/model_loader/weight_utils.py"
    must_replace(
        p,
        """        if disable_mmap:
            with open(st_file, "rb") as f:
                result = safetensors.torch.load(f.read())
                for name in sorted(result.keys()):
                    yield name, result[name]
        else:
            with safetensors.safe_open(st_file, framework="pt", device="cpu") as f:
                for name in f.keys():
                    yield name, f.get_tensor(name)""",
        """        _skip_experts = __import__("os").environ.get("XIAOTU_EXPERT_PAGING", "0") == "1"
        if disable_mmap:
            with open(st_file, "rb") as f:
                result = safetensors.torch.load(f.read())
                for name in sorted(result.keys()):
                    if _skip_experts and ".mlp.experts." in name:
                        continue
                    yield name, result[name]
        else:
            with safetensors.safe_open(st_file, framework="pt", device="cpu") as f:
                for name in f.keys():
                    if _skip_experts and ".mlp.experts." in name:
                        continue
                    yield name, f.get_tensor(name)""",
        "weight_utils.skip_paged_experts",
    )
    patched.append(p)

    # 17. srt/models/qwen4_exp.py (predictive zero-weight lookahead prefetch + load skip)
    p = overlay / "srt/models/qwen4_exp.py"
    must_replace(
        p,
        "        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)\n",
        """        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        _pf_tgt = getattr(self, "_next_paged_prefetch_target", None)
        if _pf_tgt is not None and 0 < hidden_states.shape[0] <= 16:
            _nxt_gate, _nxt_exp = _pf_tgt
            _nxt_cache = getattr(_nxt_exp, "_nvfp4_paged_cache", None)
            if _nxt_cache is not None:
                _pred_out = _nxt_gate(hidden_states)
                _pred_logits = _pred_out[0] if isinstance(_pred_out, tuple) else _pred_out
                _pf_k = min(
                    int(_pred_logits.shape[-1]),
                    int(__import__("os").environ.get("XIAOTU_EXPERT_PREFETCH_TOPK", "8") or 8),
                )
                if _pf_k > 0:
                    _pred_ids = torch.topk(_pred_logits, k=_pf_k, dim=-1).indices
                    _nxt_cache.prefetch_async(_pred_ids.reshape(-1).tolist())
""",
        "qwen4_exp.predictive_expert_prefetch",
    )
    must_replace(
        p,
        "        for i in range(self.start_layer, self.end_layer):\n",
        """        if (
            not getattr(self, "_xtn4_prefetch_wired", False)
            and __import__("os").environ.get("XIAOTU_EXPERT_PAGING", "0") == "1"
            and __import__("os").environ.get("XIAOTU_EXPERT_PREFETCH", "1") == "1"
        ):
            self._xtn4_prefetch_wired = True
            for _li in range(self.start_layer, self.end_layer - 1):
                _cur_l = self.layers[_li]
                _nxt_l = self.layers[_li + 1]
                _nxt_mlp = getattr(_nxt_l, "mlp", None)
                _nxt_gate = getattr(_nxt_mlp, "gate", None) if _nxt_mlp is not None else None
                _nxt_exp = getattr(_nxt_mlp, "experts", None) if _nxt_mlp is not None else None
                if (
                    _nxt_gate is not None
                    and _nxt_exp is not None
                    and getattr(_nxt_exp, "_nvfp4_paged_cache", None) is not None
                ):
                    _cur_l._next_paged_prefetch_target = (_nxt_gate, _nxt_exp)
        for i in range(self.start_layer, self.end_layer):
""",
        "qwen4_exp.wire_next_prefetch_targets",
    )
    must_replace(
        p,
        """        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:""",
        """        for name, loaded_weight in weights:
            if __import__("os").environ.get("XIAOTU_EXPERT_PAGING", "0") == "1" and ".mlp.experts." in name:
                continue
            if "rotary_emb.inv_freq" in name:""",
        "qwen4_exp.skip_paged_experts_load",
    )
    patched.append(p)

    return patched


def build_overlay(vendor_src: Path, xiaotu_src: Path, overlay_root: Path) -> None:
    overlay_sglang = overlay_root / "sglang"
    print(f"[overlay] copying vendor base {vendor_src} -> {overlay_sglang}", flush=True)
    copy_clean_tree(vendor_src, overlay_sglang)

    copied = overlay_new_files(xiaotu_src, vendor_src, overlay_sglang)
    pager_src = Path(__file__).resolve().with_name("nvfp4_expert_pager.py")
    if pager_src.is_file():
        pager_dst = overlay_sglang / "srt" / "layers" / "moe" / "nvfp4_expert_pager.py"
        pager_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pager_src, pager_dst)
        copied.append(pager_dst)
    print(f"[overlay] copied {len(copied)} new/override files from xiaotu-sglang", flush=True)

    shim_files = patch_additive_shims(overlay_sglang)
    print(f"[overlay] applied {len(shim_files)} additive shim patches", flush=True)

    hook_files = patch_qwen4_hooks(overlay_sglang)
    print(f"[overlay] applied {len(hook_files)} Qwen4/QSA/PLE/NVFP4 hook patches", flush=True)

    for mod_name, fname, allow_kw in (
        ("xts_patch_dsv41_1214", "patch_dsv41_encoding_1214.py", "allow_missing_dsv41"),
        ("xts_patch_qwen4_serving_chat", "patch_qwen4_serving_chat.py", "allow_missing_target"),
        ("xts_patch_dsv41_output_edit", "patch_dsv41_output_edit.py", "allow_missing_target"),
        ("xts_patch_drop_cache_default", "patch_drop_cache_default.py", "allow_missing_target"),
    ):
        patcher = REPO_ROOT / "common" / "patches" / fname
        if not patcher.is_file():
            patcher = MUSA_ROOT / "tools" / fname
        spec = importlib.util.spec_from_file_location(mod_name, patcher)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load common patcher: {patcher}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        if mod.apply_or_check(overlay_sglang, check_only=False, **{allow_kw: True}) != 0:
            raise RuntimeError(f"{fname} failed on overlay")

    dsv41_files = [
        p
        for p in (
            overlay_sglang / "srt/entrypoints/openai/encoding_dsv41.py",
            overlay_sglang / "srt/entrypoints/openai/serving_chat.py",
            overlay_sglang / "srt/entrypoints/openai/chat_encoding.py",
            overlay_sglang / "srt/models/deepseek_v4.py",
            overlay_sglang / "srt/models/deepseek_v2.py",
            overlay_sglang / "srt/arg_groups/fields/model.py",
        )
        if p.is_file()
    ]
    to_compile = sorted({p for p in (copied + shim_files + hook_files + dsv41_files) if p.suffix == ".py"})
    for py_path in to_compile:
        py_compile.compile(str(py_path), doraise=True)
    print(f"[overlay] py_compile OK ({len(to_compile)} overlay files)", flush=True)


def main():
    vendor_src = Path(os.environ.get("VENDOR_SGLANG_DIR", str(VENDOR_SGLANG_DEFAULT)))
    overlay_root = Path(os.environ.get("XIAOTU_OVERLAY_DIR", str(OVERLAY_ROOT_DEFAULT)))
    if not vendor_src.is_dir():
        raise FileNotFoundError(f"Vendor sglang directory not found: {vendor_src}")
    build_overlay(vendor_src, XIAOTU_SGLANG, overlay_root)


if __name__ == "__main__":
    main()
