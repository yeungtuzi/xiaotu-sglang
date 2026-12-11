#!/usr/bin/env python3
"""Extract standalone BF16 MTP checkpoint from Qwen3.8-Flash-Next-FP8.

Dequantizes block-quantized FP8 MTP weights (128x128 blocks with *_scale_inv)
to BF16 while preserving non-quantized BF16 MTP weights unchanged, and writes
a standalone model.safetensors + quantization-free config.json for TP=2 use.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import torch
from safetensors import safe_open
from safetensors.torch import save_file


DEFAULT_SRC = pathlib.Path("/data/models/Qwen/Qwen3.8-Flash-Next-FP8")
DEFAULT_DST = pathlib.Path("/h/looped_mtp/qfn_mtp_bf16")


def extract_bf16_mtp(src_dir: pathlib.Path, dst_dir: pathlib.Path) -> None:
    index_path = src_dir / "model.safetensors.index.json"
    cfg_path = src_dir / "config.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]

    mtp_keys = sorted(k for k in weight_map if k.startswith("mtp."))
    scale_keys = {k for k in mtp_keys if k.endswith("_scale_inv")}
    tensor_keys = [k for k in mtp_keys if k not in scale_keys]

    # Group reads by shard file to minimize file opens.
    by_shard: dict[str, list[str]] = {}
    for k in mtp_keys:
        by_shard.setdefault(weight_map[k], []).append(k)

    raw_tensors: dict[str, torch.Tensor] = {}
    for shard_name, keys in sorted(by_shard.items()):
        shard_path = src_dir / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in keys:
                raw_tensors[k] = f.get_tensor(k)

    out_tensors: dict[str, torch.Tensor] = {}
    dequant_count = 0
    copy_count = 0

    for k in tensor_keys:
        w = raw_tensors[k]
        scale_key = f"{k}_scale_inv"
        if scale_key in raw_tensors:
            s_inv = raw_tensors[scale_key]
            assert w.ndim == 2 and s_inv.ndim == 2, (
                f"Expected 2D weight & scale for {k}, got {w.shape} & {s_inv.shape}"
            )
            expanded = (
                s_inv.float()
                .repeat_interleave(128, dim=0)
                .repeat_interleave(128, dim=1)
            )
            assert expanded.shape[0] >= w.shape[0] and expanded.shape[1] >= w.shape[1], (
                f"Scale shape mismatch for {k}: {expanded.shape} vs {w.shape}"
            )
            expanded = expanded[: w.shape[0], : w.shape[1]]
            deq = (w.float() * expanded).to(torch.bfloat16)
            assert deq.shape == w.shape, f"Shape mismatch {deq.shape} vs {w.shape}"
            assert torch.isfinite(deq).all(), f"Non-finite values in dequantized {k}"
            out_tensors[k] = deq.contiguous()
            dequant_count += 1
        else:
            if w.is_floating_point():
                assert torch.isfinite(w).all(), f"Non-finite values in {k}"
            out_tensors[k] = w.contiguous()
            copy_count += 1

    dst_dir.mkdir(parents=True, exist_ok=True)
    out_safetensors = dst_dir / "model.safetensors"
    save_file(out_tensors, str(out_safetensors))

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.pop("quantization_config", None)
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict):
        text_cfg.pop("quantization_config", None)
    (dst_dir / "config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    total_bytes = sum(t.numel() * t.element_size() for t in out_tensors.values())
    print(
        f"[extract_bf16_mtp] src={src_dir} -> dst={dst_dir}\n"
        f"  dequantized={dequant_count} copied={copy_count} ignored_scales={len(scale_keys)}\n"
        f"  total_tensors={len(out_tensors)} total_bytes={total_bytes / (1024**3):.3f} GiB\n"
        f"  saved={out_safetensors} ({out_safetensors.stat().st_size / (1024**3):.3f} GiB)"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=pathlib.Path, default=DEFAULT_SRC)
    ap.add_argument("--dst", type=pathlib.Path, default=DEFAULT_DST)
    args = ap.parse_args()
    extract_bf16_mtp(args.src, args.dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
