#!/usr/bin/env python3
"""Export trained Qwen3.8-27B MTP checkpoints into SGLang-ready BF16 and Block-128 FP8 draft dirs.

Each exported directory contains:
- `mtp.safetensors`: exact HF `mtp.*` weights (BF16 or block-[128,128] FP8 E4M3 + `weight_scale_inv`)
- `pr_weights.safetensors`: Parallel Reconsideration weights (`pr_self_query_*`, `pr_halt_*`) if enabled
- `model.safetensors.index.json`: points ONLY to `mtp.safetensors` so SGLang skips reading 65 target shards
- `config.json`: stripped of `quantization_config` for BF16 draft loading (`--speculative-draft-model-quantization unquant`),
  or keeping `quantization_config` for FP8 draft loading
- Symlinks to tokenizer / chat_template / generation metadata from `/data/models/Qwen/Qwen3.8-27B-FP8`
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib

import torch
from safetensors.torch import save_file

from model_trainable_qwen38_mtp import TrainableQwen38MTP


META_SYMLINK_GLOBS = (
    "tokenizer*",
    "vocab*",
    "merges*",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template*",
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


def _export_one_dir(
    out_dir: pathlib.Path,
    *,
    base_model_dir: pathlib.Path,
    mtp_sd: dict[str, torch.Tensor],
    pr_sd: dict[str, torch.Tensor],
    is_fp8: bool,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Save mtp.safetensors (+ model.safetensors.index.json mapping ONLY mtp.* keys)
    mtp_path = out_dir / "mtp.safetensors"
    save_file(mtp_sd, str(mtp_path))

    total_bytes = sum(t.numel() * t.element_size() for t in mtp_sd.values())
    index_obj = {
        "metadata": {"total_size": int(total_bytes)},
        "weight_map": {k: "mtp.safetensors" for k in sorted(mtp_sd.keys())},
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
    )

    # 2) Save pr_weights.safetensors separately if present
    pr_path = None
    if pr_sd:
        pr_path = out_dir / "pr_weights.safetensors"
        save_file(pr_sd, str(pr_path))

    # 3) Write config.json (remove quantization_config for BF16 export; keep for FP8)
    cfg = json.loads((base_model_dir / "config.json").read_text(encoding="utf-8"))
    if not is_fp8:
        cfg.pop("quantization_config", None)
        if "text_config" in cfg and isinstance(cfg["text_config"], dict):
            cfg["text_config"].pop("quantization_config", None)
    (out_dir / "config.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 4) Symlink tokenizer and template assets cleanly
    for pat in META_SYMLINK_GLOBS:
        for src in base_model_dir.glob(pat):
            dst = out_dir / src.name
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            os.symlink(str(src), str(dst))

    return {
        "dir": str(out_dir),
        "format": "fp8_block128" if is_fp8 else "bf16",
        "mtp_tensors": len(mtp_sd),
        "mtp_size_MiB": round(mtp_path.stat().st_size / (1024**2), 2),
        "pr_weights_path": str(pr_path) if pr_path else None,
        "pr_tensors": len(pr_sd),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--base-model-dir", type=pathlib.Path, default=pathlib.Path("/data/models/Qwen/Qwen3.8-27B-FP8"))
    ap.add_argument("--enable-pr", action="store_true")
    ap.add_argument("--pr-version", type=int, choices=[1, 2], default=2)
    ap.add_argument("--pr-rank", type=int, default=640)
    ap.add_argument("--formats", nargs="+", choices=["bf16", "fp8"], default=["bf16", "fp8"])
    args = ap.parse_args()

    mtp = TrainableQwen38MTP.from_pretrained(
        args.base_model_dir,
        enable_pr=args.enable_pr,
        pr_rank=args.pr_rank,
        pr_version=args.pr_version,
        init_ckpt=args.ckpt,
        dtype=torch.bfloat16,
    )
    pr_sd = mtp.export_pr_state_dict() if args.enable_pr else {}
    summary: dict[str, object] = {
        "source_ckpt": str(args.ckpt),
        "enable_pr": bool(args.enable_pr),
        "exports": {},
    }

    if "bf16" in args.formats:
        info = _export_one_dir(
            args.out_dir / "bf16",
            base_model_dir=args.base_model_dir,
            mtp_sd=mtp.export_mtp_bf16_state_dict(),
            pr_sd=pr_sd,
            is_fp8=False,
        )
        summary["exports"]["bf16"] = info  # type: ignore[index]
        print(f"[export bf16] {json.dumps(info)}", flush=True)

    if "fp8" in args.formats:
        info = _export_one_dir(
            args.out_dir / "fp8",
            base_model_dir=args.base_model_dir,
            mtp_sd=mtp.export_mtp_fp8_state_dict(),
            pr_sd=pr_sd,
            is_fp8=True,
        )
        summary["exports"]["fp8"] = info  # type: ignore[index]
        print(f"[export fp8] {json.dumps(info)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "export_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
