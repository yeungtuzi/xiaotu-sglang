#!/usr/bin/env python3
"""Idempotent anchored patcher for SGLang (`qsa-on-main`) whole-layer NVFP4 hybrid inference.

Applies 6 surgical, opt-in (`XTS_CPU_EXPERTS=1`) edits and installs
`srt/layers/moe/cuda_hybrid_nvfp4_moe.py` into the target SGLang python tree:
  1. `fused_moe_triton/layer.py` (__init__ / create_weights): place offloaded layers on CPU
  2. `fused_moe_triton/layer.py` (forward): route offloaded layers to `forward_nvfp4_hybrid_moe`
  3. `quantization/modelopt_quant.py` (create_weights): skip swizzled blockscale alloc on CPU layers
  4. `quantization/modelopt_quant.py` (process_weights_after_loading): attach `MOE_NVFP4` & free duplicates
  5. `model_loader/loader.py` (device_loading_context): prevent staging CPU-resident layers to GPU
  6. `model_executor/model_runner.py` (initialize): preallocate 2-slot NVFP4 Tile-Ring before KV pool sizing

GPU-resident layers (and MTP FP8 layers) keep the native SGLang / SM120 NVFP4 execution path
100% untouched. Zero hot-expert pool is used — strictly whole-layer residency.

Usage:
  python3 cuda/sm120/patch_sglang_sm120_hybrid.py --sglang-root /path/to/sglang/python/sglang --check
  python3 cuda/sm120/patch_sglang_sm120_hybrid.py --sglang-root /path/to/sglang/python/sglang --apply
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path
import shutil
import sys
from typing import List


HERE = Path(__file__).resolve().parent
HYBRID_MODULE_SRC = HERE / "cuda_hybrid_nvfp4_moe.py"
HYBRID_MODULE_REL = Path("srt/layers/moe/cuda_hybrid_nvfp4_moe.py")


@dataclass(frozen=True)
class PatchEntry:
    name: str
    rel_path: str
    sentinel: str
    old: str
    new: str


PATCHES: List[PatchEntry] = [
    PatchEntry(
        name="fused_moe_cpu_nvfp4_create_weights",
        rel_path="srt/layers/moe/fused_moe_triton/layer.py",
        sentinel="XTS_SM120_CPU_NVFP4_CREATE_WEIGHTS",
        old=(
            "        self.supports_deferred_finalize = False\n\n"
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
            "        self.supports_deferred_finalize = False\n\n"
            "        # XTS_SM120_CPU_NVFP4_CREATE_WEIGHTS\n"
            "        from sglang.srt.layers.moe.cuda_hybrid_nvfp4_moe import is_layer_cpu_offloaded\n"
            "        if is_layer_cpu_offloaded(self.layer_id, prefix, self.quant_method):\n"
            "            self._xts_cpu_nvfp4_experts = True\n"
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
            "            self._xts_cpu_nvfp4_experts = False\n"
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
        name="fused_moe_cpu_nvfp4_forward",
        rel_path="srt/layers/moe/fused_moe_triton/layer.py",
        sentinel="XTS_SM120_NVFP4_HYBRID_FORWARD",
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
            "        # XTS_SM120_NVFP4_HYBRID_FORWARD\n"
            "        if getattr(self, \"_xts_nvfp4_hybrid_engine\", None) is not None:\n"
            "            from sglang.srt.layers.moe.cuda_hybrid_nvfp4_moe import forward_nvfp4_hybrid_moe\n"
            "            return forward_nvfp4_hybrid_moe(self, hidden_states, topk_output)\n"
            "        if self._use_ascend_fuseep:\n"
        ),
    ),
    PatchEntry(
        name="modelopt_nvfp4_skip_swizzle_cpu",
        rel_path="srt/layers/quantization/modelopt_quant.py",
        sentinel="XTS_SM120_SKIP_CPU_SWIZZLE",
        old=(
            "        skip_swizzled_blockscales = (\n"
            "            self.enable_flashinfer_trtllm_moe\n"
            "            or moe_runner_backend.is_flashinfer_megamoe()\n"
            "            or moe_runner_backend.is_marlin()\n"
            "            or moe_runner_backend.is_lora_marlin()\n"
            "            or moe_runner_backend.is_auto()\n"
            "        )\n"
        ),
        new=(
            "        # XTS_SM120_SKIP_CPU_SWIZZLE\n"
            "        skip_swizzled_blockscales = (\n"
            "            self.enable_flashinfer_trtllm_moe\n"
            "            or moe_runner_backend.is_flashinfer_megamoe()\n"
            "            or moe_runner_backend.is_marlin()\n"
            "            or moe_runner_backend.is_lora_marlin()\n"
            "            or moe_runner_backend.is_auto()\n"
            "            or getattr(layer, \"_xts_cpu_nvfp4_experts\", False)\n"
            "        )\n"
        ),
    ),
    PatchEntry(
        name="modelopt_nvfp4_attach_cpu_hybrid",
        rel_path="srt/layers/quantization/modelopt_quant.py",
        sentinel="XTS_SM120_ATTACH_CPU_NVFP4",
        old=(
            "            layer.w13_weight_scale.data = deinterleave_w13(\n"
            "                layer.w13_weight_scale.data, up_first=up_first\n"
            "            )\n"
            "            layer._w13_deinterleaved = True\n\n"
            "        if get_moe_a2a_backend().is_megamoe():\n"
        ),
        new=(
            "            layer.w13_weight_scale.data = deinterleave_w13(\n"
            "                layer.w13_weight_scale.data, up_first=up_first\n"
            "            )\n"
            "            layer._w13_deinterleaved = True\n\n"
            "        # XTS_SM120_ATTACH_CPU_NVFP4\n"
            "        if getattr(layer, \"_xts_cpu_nvfp4_experts\", False):\n"
            "            from sglang.srt.layers.moe.cuda_hybrid_nvfp4_moe import attach_nvfp4_cpu_moe_engine\n"
            "            attach_nvfp4_cpu_moe_engine(layer)\n"
            "            return\n\n"
            "        if get_moe_a2a_backend().is_megamoe():\n"
        ),
    ),
    PatchEntry(
        name="loader_skip_staging_cpu_nvfp4",
        rel_path="srt/model_loader/loader.py",
        sentinel="XTS_SM120_SKIP_STAGE_CPU_NVFP4",
        old=(
            "def device_loading_context(module: torch.nn.Module, target_device: torch.device):\n"
            "    if target_device.type == \"cpu\":\n"
            "        yield module\n"
            "        return\n"
        ),
        new=(
            "def device_loading_context(module: torch.nn.Module, target_device: torch.device):\n"
            "    # XTS_SM120_SKIP_STAGE_CPU_NVFP4\n"
            "    if target_device.type == \"cpu\" or getattr(module, \"_xts_cpu_nvfp4_experts\", False):\n"
            "        yield module\n"
            "        return\n"
        ),
    ),
    PatchEntry(
        name="model_runner_prealloc_nvfp4_tile_ring",
        rel_path="srt/model_executor/model_runner.py",
        sentinel="XTS_SM120_PREALLOC_NVFP4_TILE_RING",
        old="        prepare_moe_topk(model=self.model, model_config=self.model_config)\n",
        new=(
            "        prepare_moe_topk(model=self.model, model_config=self.model_config)\n"
            "        # XTS_SM120_PREALLOC_NVFP4_TILE_RING\n"
            "        from sglang.srt.layers.moe.cuda_hybrid_nvfp4_moe import prealloc_nvfp4_tile_ring\n"
            "        prealloc_nvfp4_tile_ring(self.model)\n"
        ),
    ),
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sync_runtime_module(sglang_root: Path, check_only: bool) -> int:
    if not HYBRID_MODULE_SRC.exists():
        print(f"[FAIL] missing source module {HYBRID_MODULE_SRC}", file=sys.stderr)
        return 1
    dst = sglang_root / HYBRID_MODULE_REL
    src_hash = _sha256(HYBRID_MODULE_SRC)
    if dst.exists() and _sha256(dst) == src_hash:
        print(f"[skip] runtime_module: {HYBRID_MODULE_REL} up to date")
        return 0
    if check_only:
        state = "outdated" if dst.exists() else "missing"
        print(f"[pending] runtime_module: {dst} is {state}")
        return 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(HYBRID_MODULE_SRC, dst)
    print(f"[applied] runtime_module: copied {HYBRID_MODULE_SRC.name} -> {dst}")
    return 0


def run_patcher(sglang_root: Path, check_only: bool) -> int:
    failures = sync_runtime_module(sglang_root, check_only=check_only)
    for p in PATCHES:
        fpath = sglang_root / p.rel_path
        if not fpath.exists():
            print(f"[FAIL] {p.name}: missing file {fpath}", file=sys.stderr)
            failures += 1
            continue
        text = fpath.read_text(encoding="utf-8")
        if p.sentinel in text:
            print(f"[skip] {p.name}: already applied ({p.rel_path})")
            continue
        cnt = text.count(p.old)
        if cnt != 1:
            print(
                f"[FAIL] {p.name}: expected 1 anchor in {p.rel_path}, found {cnt}",
                file=sys.stderr,
            )
            failures += 1
            continue
        if check_only:
            print(f"[pending] {p.name}: anchor ready in {p.rel_path}")
            failures += 1
            continue
        fpath.write_text(text.replace(p.old, p.new, 1), encoding="utf-8")
        print(f"[applied] {p.name}: patched {p.rel_path}")

    for mod_name, fname, allow_kw in (
        ("xts_patch_dsv41_1214", "patch_dsv41_encoding_1214.py", "allow_missing_dsv41"),
        ("xts_patch_qwen4_serving_chat", "patch_qwen4_serving_chat.py", "allow_missing_target"),
        ("xts_patch_dsv41_output_edit", "patch_dsv41_output_edit.py", "allow_missing_target"),
        ("xts_patch_drop_cache_default", "patch_drop_cache_default.py", "allow_missing_target"),
    ):
        patcher = HERE.parents[1] / "common" / "patches" / fname
        if not patcher.is_file():
            patcher = HERE.parent / "tools" / fname
        spec = importlib.util.spec_from_file_location(mod_name, patcher)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load common patcher: {patcher}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        if mod.apply_or_check(sglang_root, check_only=check_only, **{allow_kw: True}) != 0:
            failures += 1
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description="Idempotent SGLang patcher for SM120 NVFP4 whole-layer hybrid MoE")
    ap.add_argument(
        "--sglang-root",
        type=Path,
        required=True,
        help="Path to sglang/python/sglang directory",
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Check status without modifying files")
    mode.add_argument("--apply", action="store_true", help="Copy runtime module and apply missing patches")
    args = ap.parse_args()

    rc = run_patcher(args.sglang_root.resolve(), check_only=args.check)
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
