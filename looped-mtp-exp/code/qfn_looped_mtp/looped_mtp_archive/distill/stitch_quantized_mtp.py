#!/usr/bin/env python3
"""Stitch trained BF16 Phase 2 Self-Query + Stick-Breaking Gate onto native MXFP4 or FP8 MTP base weights."""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

DEFAULT_MXFP4_DIR = pathlib.Path("/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4")
DEFAULT_FP8_DIR = pathlib.Path("/data/models/Qwen/Qwen3.8-Flash-Next-FP8")
DEFAULT_TRAINED_CKPT = pathlib.Path(
    "/d/looped_mtp_pool50k/ckpts/pool50k_full_hidden/best_gamma_mtp.safetensors"
)

PHASE2_KEYS = (
    "mtp.mtp_halt_gate.proj.bias",
    "mtp.mtp_halt_gate.proj.weight",
    "mtp.mtp_self_query.down.weight",
    "mtp.mtp_self_query.norm_weight",
    "mtp.mtp_self_query.up.weight",
)


def stitch_quantized(
    *,
    quant: str,
    trained_ckpt: pathlib.Path,
    src_dir: pathlib.Path,
    out_dir: pathlib.Path,
) -> dict:
    index_path = src_dir / "model.safetensors.index.json"
    cfg_path = src_dir / "config.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing {index_path}")
    if not trained_ckpt.exists():
        raise FileNotFoundError(f"Missing {trained_ckpt}")

    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    mtp_keys = sorted(k for k in weight_map if k.startswith("mtp."))
    if not mtp_keys:
        raise RuntimeError(f"No mtp.* keys found in {index_path}")

    by_shard: dict[str, list[str]] = {}
    for k in mtp_keys:
        by_shard.setdefault(weight_map[k], []).append(k)

    out_tensors: dict[str, torch.Tensor] = {}
    for shard_name, keys in sorted(by_shard.items()):
        shard_path = src_dir / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in keys:
                t = f.get_tensor(k)
                if t.is_floating_point():
                    assert torch.isfinite(t.float()).all(), f"Non-finite base weight {k} in {shard_path}"
                out_tensors[k] = t.contiguous()

    base_count = len(out_tensors)

    added_keys: list[str] = []
    with safe_open(str(trained_ckpt), framework="pt", device="cpu") as f:
        avail = set(f.keys())
        for k in PHASE2_KEYS:
            if k not in avail:
                raise KeyError(f"Missing trained Phase 2 key {k} in {trained_ckpt}")
            t = f.get_tensor(k).to(torch.bfloat16)
            assert torch.isfinite(t).all(), f"Non-finite Phase 2 tensor {k}"
            out_tensors[k] = t.contiguous()
            added_keys.append(k)

    if len(added_keys) != 5:
        raise RuntimeError(f"Expected 5 Phase 2 keys, got {len(added_keys)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out_tensors, str(out_dir / "model.safetensors"))

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if quant == "fp8":
        qc = cfg.get("quantization_config")
        if isinstance(qc, dict):
            ntc = list(qc.get("modules_to_not_convert", []))
            for mod_name in (
                "mtp.mtp_self_query",
                "mtp.mtp_self_query.down",
                "mtp.mtp_self_query.up",
                "mtp.mtp_halt_gate",
                "mtp.mtp_halt_gate.proj",
            ):
                if mod_name not in ntc:
                    ntc.append(mod_name)
            qc["modules_to_not_convert"] = ntc
    (out_dir / "config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    hqc_src = src_dir / "hf_quant_config.json"
    if hqc_src.exists():
        shutil.copy2(hqc_src, out_dir / "hf_quant_config.json")

    total_bytes = sum(t.numel() * t.element_size() for t in out_tensors.values())
    info = {
        "quant": quant,
        "src_dir": str(src_dir),
        "trained_ckpt": str(trained_ckpt),
        "out_dir": str(out_dir),
        "base_mtp_tensors": base_count,
        "added_phase2_keys": added_keys,
        "total_tensors": len(out_tensors),
        "total_gib": round(total_bytes / (1024**3), 3),
        "safetensors_gib": round((out_dir / "model.safetensors").stat().st_size / (1024**3), 3),
    }
    print(f"[stitch_quantized] {json.dumps(info)}", flush=True)
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", choices=["mxfp4", "fp8"], required=True)
    ap.add_argument("--trained-ckpt", type=pathlib.Path, default=DEFAULT_TRAINED_CKPT)
    ap.add_argument("--src-dir", type=pathlib.Path, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    args = ap.parse_args()

    src_dir = args.src_dir or (DEFAULT_MXFP4_DIR if args.quant == "mxfp4" else DEFAULT_FP8_DIR)
    out_dir = args.out_dir or pathlib.Path(
        f"/d/looped_mtp_pool50k/ckpts/stitched_pool50k_hidden_{args.quant}"
    )
    stitch_quantized(
        quant=args.quant,
        trained_ckpt=args.trained_ckpt,
        src_dir=src_dir,
        out_dir=out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
