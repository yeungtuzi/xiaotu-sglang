#!/usr/bin/env python3
"""Re-quantize trained BF16 Looped MTP checkpoints back to SGLang W4A8_MXFP4_FP8 format.

OCP MXFP4 spec used by Qwen3.8-Flash-Next-MTP-MXFP4 (Verified against native safetensors):
  - Weight packing: 2 x E2M1 4-bit nibbles per uint8 along input dim:
      byte = (even_elem_nibble & 0x0F) | ((odd_elem_nibble & 0x0F) << 4)
  - E2M1 positive magnitudes (indices 0..7):
      [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], sign bit = 0x8
  - Group size: 32 along input dim (last dim of [out_features, in_features])
  - Block scale: UE8M0 uint8 exponent with bias 127 (pow(2, s - 127)):
      s = clamp(ceil(log2(amax / 6.0)) + 127, 0, 254), with all-zero block -> 0

Non-expert parameters (attention, shared expert, HC mixer, fusion layers, Phase 2/4
Looped MTP adapters) remain BF16 so only routed MoE experts (`mlp.experts.*`) are
packed into MXFP4, matching `hf_quant_config.json` and `config.json` from `--ref-mxfp4-dir`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import shutil
import time
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

_E2M1_LUT = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)
_GROUP_SIZE = 32
_DEFAULT_REF_MXFP4_DIR = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"


def _is_routed_expert_weight(key: str) -> bool:
    return (
        ".mlp.experts." in key
        and key.endswith(".weight")
        and any(p in key for p in (".gate_proj.", ".up_proj.", ".down_proj."))
    )


def _quantize_e2m1_ties_to_even(normed: torch.Tensor) -> torch.Tensor:
    """Quantize scaled values to 4-bit E2M1 indices using IEEE ties-to-even rounding."""
    sign = (normed < 0).to(torch.uint8) * 8
    ax = normed.abs()
    # Strictly monotonic thresholds implement ties-to-even onto magnitudes [0,0.5,1,1.5,2,3,4,6]
    idx = (
        (ax > 0.25).to(torch.uint8)
        + (ax >= 0.75).to(torch.uint8)
        + (ax > 1.25).to(torch.uint8)
        + (ax >= 1.75).to(torch.uint8)
        + (ax > 2.5).to(torch.uint8)
        + (ax >= 3.5).to(torch.uint8)
        + (ax > 5.0).to(torch.uint8)
    )
    return sign | idx


def quantize_tensor_mxfp4(
    weight: torch.Tensor,
    group_size: int = _GROUP_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D [out_features, in_features] weight tensor to MXFP4 uint8 + UE8M0 scale."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    out_features, in_features = weight.shape
    if in_features % group_size != 0:
        raise ValueError(
            f"in_features={in_features} must be divisible by group_size={group_size}"
        )

    w_f32 = weight.detach().to(torch.float32)
    wg = w_f32.view(out_features, in_features // group_size, group_size)
    amax = wg.abs().amax(dim=-1)
    is_zero = amax == 0
    exp = torch.ceil(torch.log2(amax.clamp(min=2.0**-126) / 6.0))
    scale_i32 = (exp + 127.0).clamp(0.0, 254.0).to(torch.int32)
    scale_i32 = torch.where(is_zero, torch.zeros_like(scale_i32), scale_i32)
    scale_u8 = scale_i32.to(torch.uint8)

    scale_f32 = torch.pow(2.0, scale_i32.to(torch.float32) - 127.0).unsqueeze(-1)
    normed = torch.where(is_zero.unsqueeze(-1), torch.zeros_like(wg), wg / scale_f32)

    nibbles = _quantize_e2m1_ties_to_even(normed).view(out_features, in_features // 2, 2)
    packed_u8 = (nibbles[..., 0] & 0x0F) | ((nibbles[..., 1] & 0x0F) << 4)
    return packed_u8.contiguous(), scale_u8.contiguous()


def dequantize_tensor_mxfp4(
    packed_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    group_size: int = _GROUP_SIZE,
) -> torch.Tensor:
    """Dequantize MXFP4 packed weight + UE8M0 scale back to float32."""
    out_features, half_in = packed_u8.shape
    in_features = half_in * 2
    lut = _E2M1_LUT.to(device=packed_u8.device)
    lo = (packed_u8 & 0x0F).to(torch.long)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
    nibbles = torch.stack([lo, hi], dim=-1).view(
        out_features, in_features // group_size, group_size
    )
    scale_f32 = torch.pow(2.0, scale_u8.to(torch.float32) - 127.0).unsqueeze(-1)
    return (lut[nibbles] * scale_f32).view(out_features, in_features)


def _iter_ckpt_tensors(ckpt_path: pathlib.Path) -> Iterable[Tuple[str, torch.Tensor]]:
    if ckpt_path.is_file():
        files = [ckpt_path]
    else:
        single = ckpt_path / "model.safetensors"
        if single.exists():
            files = [single]
        else:
            files = [pathlib.Path(p) for p in sorted(glob.glob(str(ckpt_path / "*.safetensors")))]
    if not files:
        raise FileNotFoundError(f"No safetensors found in {ckpt_path}")
    for p in files:
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for k in f.keys():
                yield k, f.get_tensor(k)


def _load_ref_mtp_experts(ref_dir: pathlib.Path) -> Dict[str, torch.Tensor]:
    """Load `mtp.*.mlp.experts.*` tensors from reference MXFP4 checkpoint."""
    idx_file = ref_dir / "model.safetensors.index.json"
    expert_tensors: Dict[str, torch.Tensor] = {}
    if idx_file.exists():
        weight_map = json.loads(idx_file.read_text()).get("weight_map", {})
        by_shard: Dict[str, List[str]] = {}
        for k, shard in weight_map.items():
            if k.startswith("mtp.") and ".mlp.experts." in k:
                by_shard.setdefault(shard, []).append(k)
        for shard, keys in sorted(by_shard.items()):
            with safe_open(str(ref_dir / shard), framework="pt", device="cpu") as f:
                for k in keys:
                    expert_tensors[k] = f.get_tensor(k)
    else:
        for k, t in _iter_ckpt_tensors(ref_dir):
            if k.startswith("mtp.") and ".mlp.experts." in k:
                expert_tensors[k] = t
    if not expert_tensors:
        raise RuntimeError(f"Found 0 mtp expert tensors in {ref_dir}")
    return expert_tensors


def convert_bf16_mtp_to_mxfp4(
    bf16_ckpt: pathlib.Path,
    out_dir: pathlib.Path,
    ref_mxfp4_dir: pathlib.Path,
    keep_orig_experts: bool = False,
    verify: bool = True,
    device: str = "cpu",
) -> Dict[str, object]:
    """Convert a BF16 MTP checkpoint into an SGLang-loadable MXFP4 directory."""
    t0 = time.perf_counter()
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 4))
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_experts = _load_ref_mtp_experts(ref_mxfp4_dir) if keep_orig_experts else {}

    out_tensors: Dict[str, torch.Tensor] = {}
    num_quantized = 0
    num_kept_orig = 0
    num_non_expert = 0
    cos_vals: List[float] = []
    rel_err_vals: List[float] = []

    q_device = torch.device(device)
    for k, t in _iter_ckpt_tensors(bf16_ckpt):
        # Map training wrapper keys cleanly if passed raw checkpoint directly
        out_k = k
        if _is_routed_expert_weight(out_k):
            scale_k = out_k[: -len(".weight")] + ".weight_scale"
            if keep_orig_experts and out_k in ref_experts and scale_k in ref_experts:
                out_tensors[out_k] = ref_experts[out_k]
                out_tensors[scale_k] = ref_experts[scale_k]
                num_kept_orig += 1
            else:
                w_dev = t.to(device=q_device)
                packed_u8, scale_u8 = quantize_tensor_mxfp4(w_dev)
                if verify:
                    dq = dequantize_tensor_mxfp4(packed_u8, scale_u8)
                    w_f32 = w_dev.to(torch.float32)
                    cos = torch.nn.functional.cosine_similarity(
                        dq.flatten(), w_f32.flatten(), dim=0
                    ).item()
                    denom = w_f32.norm().item()
                    rel = (dq - w_f32).norm().item() / max(denom, 1e-12)
                    cos_vals.append(cos)
                    rel_err_vals.append(rel)
                    if torch.isnan(dq).any() or torch.isinf(dq).any():
                        raise RuntimeError(f"NaN/Inf in dequantized {out_k}")
                out_tensors[out_k] = packed_u8.cpu()
                out_tensors[scale_k] = scale_u8.cpu()
                num_quantized += 1
        elif out_k.endswith(".weight_scale") and ".mlp.experts." in out_k:
            # Skip duplicate scale keys if input already contains scales
            continue
        else:
            out_tensors[out_k] = t.cpu().contiguous()
            num_non_expert += 1

    # Copy config.json & hf_quant_config.json from reference MXFP4 dir
    for fname in ("config.json", "hf_quant_config.json"):
        src = ref_mxfp4_dir / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing {fname} in --ref-mxfp4-dir: {src}")
        shutil.copy2(src, out_dir / fname)

    out_file = out_dir / "model.safetensors"
    save_file(out_tensors, str(out_file))
    elapsed = time.perf_counter() - t0

    report: Dict[str, object] = {
        "bf16_ckpt": str(bf16_ckpt),
        "ref_mxfp4_dir": str(ref_mxfp4_dir),
        "out_dir": str(out_dir),
        "keep_orig_experts": keep_orig_experts,
        "total_tensors": len(out_tensors),
        "num_quantized_experts_proj": num_quantized,
        "num_kept_orig_experts_proj": num_kept_orig,
        "num_non_expert_tensors": num_non_expert,
        "size_gib": round(out_file.stat().st_size / (1024**3), 4),
        "elapsed_sec": round(elapsed, 2),
        "cos_min": round(min(cos_vals), 6) if cos_vals else None,
        "cos_mean": round(sum(cos_vals) / len(cos_vals), 6) if cos_vals else None,
        "rel_err_mean": round(sum(rel_err_vals) / len(rel_err_vals), 6) if rel_err_vals else None,
        "rel_err_max": round(max(rel_err_vals), 6) if rel_err_vals else None,
    }
    (out_dir / "quant_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Quantize BF16 MTP checkpoint to W4A8_MXFP4_FP8.")
    ap.add_argument("--bf16-ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument(
        "--ref-mxfp4-dir",
        type=pathlib.Path,
        default=pathlib.Path(_DEFAULT_REF_MXFP4_DIR),
    )
    ap.add_argument("--keep-orig-experts", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    report = convert_bf16_mtp_to_mxfp4(
        bf16_ckpt=args.bf16_ckpt,
        out_dir=args.out_dir,
        ref_mxfp4_dir=args.ref_mxfp4_dir,
        keep_orig_experts=args.keep_orig_experts,
        verify=not args.no_verify,
        device=args.device,
    )
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
