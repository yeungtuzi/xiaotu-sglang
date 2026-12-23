#!/usr/bin/env python3
"""Idempotent, GPU-agnostic DS41F output-side rank-2 edit patcher (OpenUncensored).

The Uncensored 1214 checkpoint applies per-layer rank-2 linear edits to
``attn.wo_b.weight`` (layers 0..31) and ``shared_experts.w2.weight`` (layers
10..39) with ``np=false`` (no row-norm rescaling):

    W' = W - s * B @ B^T @ W        (B: [hidden, 2], s: scalar)

Because neither module adds bias in DeepSeek-V4.1-Flash, computing

    y' = y + (y @ B) @ (-s B^T)

on the projection output is mathematically identical to rewriting the FP8
weights, commutes with tensor-parallel all-reduce, leaves the 510 GB checkpoint
untouched on disk, and avoids FP8 block requantization error.

Updates a target ``sglang/python/sglang`` tree cleanly (including in-place
upgrade from the initial v1 patch):
  * ``srt/models/deepseek_v4.py``:
      - Inject ``_xts_dsv41_output_edit`` (using fused ``torch.addmm`` on 2D)
        and ``_xts_dsv41_output_edit_load`` (non-persistent buffers, active
        compute dtype inferred from ``input_layernorm``, PP ``start_layer``..
        ``end_layer``, strict error if explicit path is missing).
      - Hook ``MQALayer.forward`` immediately after ``self.wo_b(...)`` (before
        any ``mhc_post_fusion`` combine/norm fusion on TP=4 Blackwell).
      - Call ``_xts_dsv41_output_edit_load(self)`` after weight loading
        (target model only, not NextN/DSpark draft stages).
  * ``srt/models/deepseek_v2.py``:
      - Add ``DeepseekV2MLP._xts_apply_output_edit`` and hook every forward
        return path (standard path plus SM90/DeepGEMM & NVFP4 fast paths).

Environment (runtime):
  XTS_DS41F_OUTPUT_EDIT_PATH     path to edit.safetensors (unset/empty skips)
  XTS_DS41F_OUTPUT_EDIT_SCALE    strength multiplier (default 1.0, 0 disables)
  XTS_DS41F_OUTPUT_EDIT_DISABLE  set to 1 to disable loading
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys


_HELPER_MARKER = "# XTS_DSV41_OUTPUT_EDIT_V2"
_WO_B_MARKER = "# XTS_DSV41_OUTPUT_EDIT_WO_B_V2"
_MLP_MARKER = "def _xts_apply_output_edit(self, x: torch.Tensor)"


_HELPERS_V2 = '''def _xts_dsv41_output_edit(  # XTS_DSV41_OUTPUT_EDIT_V2
    x: torch.Tensor,
    b: Optional[torch.Tensor],
    neg_sbt: Optional[torch.Tensor],
) -> torch.Tensor:
    """Apply the OpenUncensored output-side rank-2 edit to x."""
    if b is None or neg_sbt is None or x.numel() == 0:
        return x
    if b.dtype != x.dtype:
        b = b.to(dtype=x.dtype)
        neg_sbt = neg_sbt.to(dtype=x.dtype)
    if x.ndim == 2:
        return torch.addmm(x, torch.matmul(x, b), neg_sbt)
    return x + torch.matmul(torch.matmul(x, b), neg_sbt)


def _xts_dsv41_output_edit_load(
    model: nn.Module,
    edit_path: Optional[str] = None,
) -> int:
    """Load per-layer rank-2 edit bases from edit.safetensors onto the layers."""
    import os as _xos

    def _set_edit_buf(mod: nn.Module, name: str, val: torch.Tensor) -> None:
        if hasattr(mod, "register_buffer") and hasattr(mod, "_buffers"):
            if hasattr(mod, name) and name not in mod._buffers:
                delattr(mod, name)
            mod.register_buffer(name, val, persistent=False)
        else:
            setattr(mod, name, val)

    if _xos.environ.get("XTS_DS41F_OUTPUT_EDIT_DISABLE", "").strip() == "1":
        logger.info("XTS DS41F output edit: disabled (XTS_DS41F_OUTPUT_EDIT_DISABLE=1)")
        return 0
    if edit_path is None:
        edit_path = _xos.environ.get("XTS_DS41F_OUTPUT_EDIT_PATH", "")
    edit_path = edit_path.strip()
    if not edit_path:
        return 0
    scale = float(_xos.environ.get("XTS_DS41F_OUTPUT_EDIT_SCALE", "1.0"))
    if scale == 0.0:
        logger.info("XTS DS41F output edit: disabled (XTS_DS41F_OUTPUT_EDIT_SCALE=0)")
        return 0
    if not _xos.path.isfile(edit_path):
        raise FileNotFoundError(f"XTS_DS41F_OUTPUT_EDIT_PATH not found: {edit_path}")

    from safetensors.torch import load_file as _xload

    tensors = _xload(edit_path, device="cpu")
    lm = getattr(model, "model", model)
    layers = getattr(lm, "layers", None)
    if layers is None:
        return 0
    cfg = getattr(model, "config", None)
    cfg_dtype = getattr(cfg, "torch_dtype", None) if cfg is not None else None
    if cfg_dtype == "bfloat16":
        cfg_dtype = torch.bfloat16
    elif cfg_dtype == "float16":
        cfg_dtype = torch.float16
    hidden = int(cfg.hidden_size)
    start_layer = int(getattr(lm, "start_layer", 0))
    end_layer = min(int(getattr(lm, "end_layer", len(layers))), len(layers))

    def _infer_dtype(layer_mod: nn.Module, w_dtype: torch.dtype) -> torch.dtype:
        ln = getattr(layer_mod, "input_layernorm", None)
        ln_w = getattr(ln, "weight", None) if ln is not None else None
        ln_dt = getattr(ln_w, "dtype", None)
        if ln_dt in (torch.bfloat16, torch.float16):
            return ln_dt
        if cfg_dtype in (torch.bfloat16, torch.float16):
            return cfg_dtype
        if w_dtype in (torch.bfloat16, torch.float16):
            return w_dtype
        return torch.bfloat16

    n_attn = n_mlp = 0
    for lid in range(start_layer, end_layer):
        layer = layers[lid]
        basis = tensors.get(f"basis.layer{lid}")
        if basis is None:
            continue
        if basis.ndim != 2 or basis.shape[0] != hidden:
            raise ValueError(f"bad edit basis shape {tuple(basis.shape)} for layer {lid}")
        basis = basis.float()
        attn = getattr(layer, "self_attn", None)
        s_attn = tensors.get(f"strength.layer{lid}.attn.wo_b")
        if attn is not None and s_attn is not None and getattr(attn, "wo_b", None) is not None:
            dev = attn.wo_b.weight.device
            dt = _infer_dtype(layer, attn.wo_b.weight.dtype)
            s = float(s_attn.item()) * scale
            _set_edit_buf(attn, "_xts_oe_b", basis.to(device=dev, dtype=dt).contiguous())
            _set_edit_buf(
                attn,
                "_xts_oe_neg_sbt",
                (-s * basis.T).to(device=dev, dtype=dt).contiguous(),
            )
            n_attn += 1
        mlp = getattr(layer, "mlp", None)
        se = getattr(mlp, "shared_experts", None) if mlp is not None else None
        s_mlp = tensors.get(f"strength.layer{lid}.ffn.shared_experts.w2")
        if se is not None and s_mlp is not None and getattr(se, "down_proj", None) is not None:
            dev = se.down_proj.weight.device
            dt = _infer_dtype(layer, se.down_proj.weight.dtype)
            s = float(s_mlp.item()) * scale
            _set_edit_buf(se, "_xts_oe_b", basis.to(device=dev, dtype=dt).contiguous())
            _set_edit_buf(
                se,
                "_xts_oe_neg_sbt",
                (-s * basis.T).to(device=dev, dtype=dt).contiguous(),
            )
            n_mlp += 1

    if n_attn + n_mlp == 0:
        logger.warning("XTS DS41F output edit: loaded %s but matched 0 layers", edit_path)
    else:
        logger.info(
            "XTS DS41F output edit: loaded %s (scale=%s, attn=%d, shared_mlp=%d)",
            edit_path,
            scale,
            n_attn,
            n_mlp,
        )
    return n_attn + n_mlp


'''

_CLASS_ANCHOR_PRIMARY = (
    "class DeepseekV4ForCausalLM(nn.Module):\n"
    "    supports_cuda_vmm_feature_transport = True\n"
)
_CLASS_ANCHOR_FALLBACK = "class DeepseekV4ForCausalLM(nn.Module):\n"

_WO_B_V1_TAIL_OLD = (
    "        if self.attn_tp_size > 1 and self.attn_tp_size < get_parallel().tp_size:\n"
    "            o = attn_tp_all_reduce(o)\n"
    '        if getattr(self, "_xts_oe_b", None) is not None:\n'
    "            o = _xts_dsv41_output_edit(o, self._xts_oe_b, self._xts_oe_neg_sbt)\n"
    "\n"
    "        return o\n"
)
_WO_B_V1_TAIL_CLEAN = (
    "        if self.attn_tp_size > 1 and self.attn_tp_size < get_parallel().tp_size:\n"
    "            o = attn_tp_all_reduce(o)\n"
    "\n"
    "        return o\n"
)
_WO_B_PRIMARY_OLD = (
    "        o, _ = self.wo_b(\n"
    "            o if isinstance(o, Mxfp8SwizzledInput) else o.flatten(1),\n"
    "            skip_all_reduce=mhc is not None,\n"
    "        )\n"
)
_WO_B_PRIMARY_NEW = (
    "        o, _ = self.wo_b(\n"
    "            o if isinstance(o, Mxfp8SwizzledInput) else o.flatten(1),\n"
    "            skip_all_reduce=mhc is not None,\n"
    "        )\n"
    '        if getattr(self, "_xts_oe_b", None) is not None:  # XTS_DSV41_OUTPUT_EDIT_WO_B_V2\n'
    "            o = _xts_dsv41_output_edit(o, self._xts_oe_b, self._xts_oe_neg_sbt)\n"
)
_WO_B_FALLBACK_OLD = _WO_B_V1_TAIL_CLEAN
_WO_B_FALLBACK_NEW = (
    "        if self.attn_tp_size > 1 and self.attn_tp_size < get_parallel().tp_size:\n"
    "            o = attn_tp_all_reduce(o)\n"
    '        if getattr(self, "_xts_oe_b", None) is not None:  # XTS_DSV41_OUTPUT_EDIT_WO_B_V2\n'
    "            o = _xts_dsv41_output_edit(o, self._xts_oe_b, self._xts_oe_neg_sbt)\n"
    "\n"
    "        return o\n"
)

_LOAD_PRIMARY_OLD = "            self._prewarm_mhc_kernels()\n"
_LOAD_PRIMARY_NEW = (
    "            self._prewarm_mhc_kernels()\n"
    "            _xts_dsv41_output_edit_load(self)\n"
)
_LOAD_FALLBACK_OLD = (
    "        self.post_load_weights(is_nextn=is_nextn, weight_names=weight_names)\n"
)
_LOAD_FALLBACK_NEW = (
    "        self.post_load_weights(is_nextn=is_nextn, weight_names=weight_names)\n"
    "        if not is_nextn:\n"
    "            _xts_dsv41_output_edit_load(self)\n"
)

_MLP_FRESH_OLD = (
    "        x, _ = self.down_proj(x)\n"
    "        return x\n"
    "\n"
    "\n"
    "class MoEGate(nn.Module):\n"
)
_MLP_V1_OLD = (
    "        x, _ = self.down_proj(x)\n"
    '        if getattr(self, "_xts_oe_b", None) is not None:\n'
    "            import sys as _xts_sys\n"
    '            _xts_mod = _xts_sys.modules.get("sglang.srt.models.deepseek_v4")\n'
    '            if _xts_mod is not None and hasattr(_xts_mod, "_xts_dsv41_output_edit"):\n'
    "                x = _xts_mod._xts_dsv41_output_edit(x, self._xts_oe_b, self._xts_oe_neg_sbt)\n"
    "        return x\n"
    "\n"
    "\n"
    "class MoEGate(nn.Module):\n"
)
_MLP_V2_NEW = (
    "        x, _ = self.down_proj(x)\n"
    "        return self._xts_apply_output_edit(x)\n"
    "\n"
    "    def _xts_apply_output_edit(self, x: torch.Tensor) -> torch.Tensor:\n"
    '        b = getattr(self, "_xts_oe_b", None)\n'
    '        neg_sbt = getattr(self, "_xts_oe_neg_sbt", None)\n'
    "        if b is None or neg_sbt is None or x.numel() == 0:\n"
    "            return x\n"
    "        if b.dtype != x.dtype:\n"
    "            b = b.to(dtype=x.dtype)\n"
    "            neg_sbt = neg_sbt.to(dtype=x.dtype)\n"
    "        if x.ndim == 2:\n"
    "            return torch.addmm(x, torch.matmul(x, b), neg_sbt)\n"
    "        return x + torch.matmul(torch.matmul(x, b), neg_sbt)\n"
    "\n"
    "\n"
    "class MoEGate(nn.Module):\n"
)

_MLP_DEEPGEMM_OLD = (
    "            deep_gemm_wrapper.gemm_nt_f8f8bf16(\n"
    "                (down_input_fp8, down_input_scale),\n"
    "                (self.down_proj.weight, self.down_proj.weight_scale_inv),\n"
    "                down_output,\n"
    "            )\n"
    "            return down_output\n"
)
_MLP_DEEPGEMM_NEW = (
    "            deep_gemm_wrapper.gemm_nt_f8f8bf16(\n"
    "                (down_input_fp8, down_input_scale),\n"
    "                (self.down_proj.weight, self.down_proj.weight_scale_inv),\n"
    "                down_output,\n"
    "            )\n"
    "            return self._xts_apply_output_edit(down_output)\n"
)

_MLP_NVFP4_OLD = (
    "            out, _ = self.down_proj((out_fp4, out_scale))\n"
    "            return out\n"
)
_MLP_NVFP4_NEW = (
    "            out, _ = self.down_proj((out_fp4, out_scale))\n"
    "            return self._xts_apply_output_edit(out)\n"
)


def _backup_once(path: Path) -> None:
    if not path.is_file():
        return
    bak = path.with_name(path.name + ".bak_pre_output_edit")
    if not bak.exists():
        shutil.copy2(path, bak)


def _write_updated(path: Path, new_text: str) -> None:
    _backup_once(path)
    path.write_text(new_text, encoding="utf-8")


def _patch_helpers(fpath: Path, check_only: bool) -> bool:
    name = "dsv41_output_edit_helpers"
    text = fpath.read_text(encoding="utf-8")
    if _HELPER_MARKER in text:
        print(f"[skip] {name}")
        return True
    if "def _xts_dsv41_output_edit(" in text:
        start = text.index("def _xts_dsv41_output_edit(")
        end = text.index("class DeepseekV4ForCausalLM(nn.Module):\n", start)
        if check_only:
            print(f"[pend] {name} (upgrade v1 -> v2 in srt/models/deepseek_v4.py)")
            return False
        _write_updated(fpath, text[:start] + _HELPERS_V2 + text[end:])
        print(f"[ ok ] {name} (upgraded v1 -> v2)")
        return True
    anchor = _CLASS_ANCHOR_PRIMARY if text.count(_CLASS_ANCHOR_PRIMARY) == 1 else _CLASS_ANCHOR_FALLBACK
    cnt = text.count(anchor)
    if cnt != 1:
        print(f"[FAIL] {name}: anchor count {cnt} in {fpath}", file=sys.stderr)
        return False
    if check_only:
        print(f"[pend] {name} (srt/models/deepseek_v4.py)")
        return False
    _write_updated(fpath, text.replace(anchor, _HELPERS_V2 + anchor, 1))
    print(f"[ ok ] {name}")
    return True


def _patch_wo_b(fpath: Path, check_only: bool) -> bool:
    name = "dsv41_output_edit_wo_b"
    text = fpath.read_text(encoding="utf-8")
    has_v1_tail = _WO_B_V1_TAIL_OLD in text
    if _WO_B_MARKER in text and not has_v1_tail:
        print(f"[skip] {name}")
        return True

    upgrading = False
    if has_v1_tail:
        if text.count(_WO_B_V1_TAIL_OLD) != 1:
            print(f"[FAIL] {name}: ambiguous v1 tail in {fpath}", file=sys.stderr)
            return False
        text = text.replace(_WO_B_V1_TAIL_OLD, _WO_B_V1_TAIL_CLEAN, 1)
        upgrading = True

    if _WO_B_MARKER not in text:
        if text.count(_WO_B_PRIMARY_OLD) == 1:
            old, new = _WO_B_PRIMARY_OLD, _WO_B_PRIMARY_NEW
        elif text.count(_WO_B_PRIMARY_OLD) == 0 and text.count(_WO_B_FALLBACK_OLD) == 1:
            old, new = _WO_B_FALLBACK_OLD, _WO_B_FALLBACK_NEW
        else:
            print(
                f"[FAIL] {name}: primary count {text.count(_WO_B_PRIMARY_OLD)}, "
                f"fallback count {text.count(_WO_B_FALLBACK_OLD)} in {fpath}",
                file=sys.stderr,
            )
            return False
        text = text.replace(old, new, 1)

    if check_only:
        tag = " (upgrade v1 -> v2)" if upgrading else ""
        print(f"[pend] {name}{tag} (srt/models/deepseek_v4.py)")
        return False
    _write_updated(fpath, text)
    print(f"[ ok ] {name}" + (" (upgraded v1 -> v2)" if upgrading else ""))
    return True


def _patch_load(fpath: Path, check_only: bool) -> bool:
    name = "dsv41_output_edit_load"
    text = fpath.read_text(encoding="utf-8")
    if "_xts_dsv41_output_edit_load(self)" in text:
        print(f"[skip] {name}")
        return True
    if text.count(_LOAD_PRIMARY_OLD) == 1:
        old, new = _LOAD_PRIMARY_OLD, _LOAD_PRIMARY_NEW
    elif text.count(_LOAD_PRIMARY_OLD) == 0 and text.count(_LOAD_FALLBACK_OLD) == 1:
        old, new = _LOAD_FALLBACK_OLD, _LOAD_FALLBACK_NEW
    else:
        print(
            f"[FAIL] {name}: primary count {text.count(_LOAD_PRIMARY_OLD)}, "
            f"fallback count {text.count(_LOAD_FALLBACK_OLD)} in {fpath}",
            file=sys.stderr,
        )
        return False
    if check_only:
        print(f"[pend] {name} (srt/models/deepseek_v4.py)")
        return False
    _write_updated(fpath, text.replace(old, new, 1))
    print(f"[ ok ] {name}")
    return True


def _patch_shared_mlp(fpath: Path, check_only: bool) -> bool:
    name = "dsv41_output_edit_shared_mlp"
    text = fpath.read_text(encoding="utf-8")
    if _MLP_MARKER in text:
        print(f"[skip] {name}")
        return True
    if text.count(_MLP_V1_OLD) == 1:
        old, upgrading = _MLP_V1_OLD, True
    elif text.count(_MLP_FRESH_OLD) == 1:
        old, upgrading = _MLP_FRESH_OLD, False
    else:
        print(
            f"[FAIL] {name}: anchor count fresh={text.count(_MLP_FRESH_OLD)} "
            f"v1={text.count(_MLP_V1_OLD)} in {fpath}",
            file=sys.stderr,
        )
        return False
    if check_only:
        tag = " (upgrade v1 -> v2)" if upgrading else ""
        print(f"[pend] {name}{tag} (srt/models/deepseek_v2.py)")
        return False
    _write_updated(fpath, text.replace(old, _MLP_V2_NEW, 1))
    print(f"[ ok ] {name}" + (" (upgraded v1 -> v2)" if upgrading else ""))
    return True


def _patch_optional_text(
    fpath: Path, name: str, marker: str, old: str, new: str, check_only: bool
) -> bool:
    text = fpath.read_text(encoding="utf-8")
    if marker in text:
        print(f"[skip] {name}")
        return True
    cnt = text.count(old)
    if cnt == 0:
        print(f"[skip] {name} (fast-path absent)")
        return True
    if cnt != 1:
        print(f"[FAIL] {name}: anchor count {cnt} in {fpath}", file=sys.stderr)
        return False
    if check_only:
        print(f"[pend] {name} ({fpath.name})")
        return False
    _write_updated(fpath, text.replace(old, new, 1))
    print(f"[ ok ] {name}")
    return True


def apply_or_check(
    sgl_root: Path, check_only: bool = False, allow_missing_target: bool = False
) -> int:
    v4_path = sgl_root / "srt/models/deepseek_v4.py"
    v2_path = sgl_root / "srt/models/deepseek_v2.py"
    if not v4_path.is_file() or not v2_path.is_file():
        if allow_missing_target:
            print("[skip] dsv41_output_edit (deepseek_v4.py/deepseek_v2.py absent)")
            return 0
        print(f"[FAIL] missing target model files under {sgl_root}", file=sys.stderr)
        return 1

    ok = True
    ok = _patch_helpers(v4_path, check_only) and ok
    ok = _patch_wo_b(v4_path, check_only) and ok
    ok = _patch_load(v4_path, check_only) and ok
    ok = _patch_shared_mlp(v2_path, check_only) and ok
    ok = _patch_optional_text(
        v2_path,
        "dsv41_output_edit_shared_mlp_deepgemm",
        "return self._xts_apply_output_edit(down_output)",
        _MLP_DEEPGEMM_OLD,
        _MLP_DEEPGEMM_NEW,
        check_only,
    ) and ok
    ok = _patch_optional_text(
        v2_path,
        "dsv41_output_edit_shared_mlp_nvfp4",
        "return self._xts_apply_output_edit(out)",
        _MLP_NVFP4_OLD,
        _MLP_NVFP4_NEW,
        check_only,
    ) and ok
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Idempotent DS41F output-side rank-2 edit patcher for SGLang."
    )
    ap.add_argument("--sglang-root", type=Path, required=True, help="Path to sglang/python/sglang")
    ap.add_argument("--check", action="store_true", help="Check status without modifying files")
    ap.add_argument(
        "--allow-missing-target",
        action="store_true",
        help="Skip cleanly if deepseek_v4.py or deepseek_v2.py is absent",
    )
    args = ap.parse_args(argv)
    return apply_or_check(
        args.sglang_root.expanduser().resolve(),
        check_only=args.check,
        allow_missing_target=args.allow_missing_target,
    )


if __name__ == "__main__":
    raise SystemExit(main())
