#!/usr/bin/env python3
"""Rebuild and audit 32K / 64K draft vocab maps using On-Policy Qwen3.8-27B generated responses.

Combines prompt tokens (weight=1) and Qwen3.8-27B generated response tokens (weight=3)
from Pass-A jsonl files, pins essential special + ASCII tokens, saves sorted int64 tensors,
and compares response-token coverage on val_1k against prompt-only token maps.
"""

from __future__ import annotations

import argparse
from collections import Counter
import glob
import json
import pathlib
from typing import Iterable

import torch
from transformers import AutoTokenizer


def collect_pinned_tokens(tokenizer, vocab_size: int) -> list[int]:
    pinned: set[int] = set()
    for tid in getattr(tokenizer, "all_special_ids", []) or []:
        if tid is not None and 0 <= int(tid) < vocab_size:
            pinned.add(int(tid))
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        val = getattr(tokenizer, attr, None)
        if val is not None and 0 <= int(val) < vocab_size:
            pinned.add(int(val))
    for tid in range(min(256, vocab_size)):
        pinned.add(tid)
    for ch in ["\n", "\t", "\r", " "] + [chr(c) for c in range(32, 127)]:
        for tid in tokenizer.encode(ch, add_special_tokens=False):
            if 0 <= int(tid) < vocab_size:
                pinned.add(int(tid))
    return sorted(pinned)


def _iter_pass_a_rows(patterns: Iterable[str]):
    files: list[str] = []
    for pat in patterns:
        files.extend(sorted(glob.glob(pat)))
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/data/models/Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--train-pass-a", nargs="+", required=True)
    ap.add_argument("--val-pass-a", nargs="+", required=True)
    ap.add_argument("--prompt-map-32k", default="/h/qwen38_27b_pr/token_maps/qwen38_27b_hot_32k.pt")
    ap.add_argument("--prompt-map-64k", default="/h/qwen38_27b_pr/token_maps/qwen38_27b_hot_64k.pt")
    ap.add_argument("--out-dir", default="/h/qwen38_27b_pr/token_maps")
    ap.add_argument("--audit-json", default="/h/qwen38_27b_pr/results/p3_onpolicy_token_map_audit.json")
    ap.add_argument("--resp-weight", type=int, default=3)
    ap.add_argument("--sizes", nargs="+", type=int, default=[32768, 65536])
    args = ap.parse_args()

    cfg = json.loads((pathlib.Path(args.model_path) / "config.json").read_text(encoding="utf-8"))
    vocab_size = int(cfg.get("text_config", cfg)["vocab_size"])
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    pinned = collect_pinned_tokens(tok, vocab_size)

    tr_counts: Counter = Counter()
    tr_rows = 0
    tr_resp_toks = 0
    for row in _iter_pass_a_rows(args.train_pass_a):
        tr_rows += 1
        ids = row["full_ids"]
        plen = int(row["prompt_len"])
        for t in ids[:plen]:
            if 0 <= t < vocab_size:
                tr_counts[t] += 1
        for t in ids[plen:]:
            if 0 <= t < vocab_size:
                tr_counts[t] += args.resp_weight
        tr_resp_toks += max(0, len(ids) - plen)

    val_prompt_counts: Counter = Counter()
    val_resp_counts: Counter = Counter()
    val_rows = 0
    for row in _iter_pass_a_rows(args.val_pass_a):
        val_rows += 1
        ids = row["full_ids"]
        plen = int(row["prompt_len"])
        for t in ids[:plen]:
            if 0 <= t < vocab_size:
                val_prompt_counts[t] += 1
        for t in ids[plen:]:
            if 0 <= t < vocab_size:
                val_resp_counts[t] += 1

    def _cov(cnt: Counter, s: set[int]) -> float:
        tot = sum(cnt.values())
        hit = sum(v for k, v in cnt.items() if k in s)
        return round(100.0 * hit / max(tot, 1), 4)

    audit: dict[str, object] = {
        "train_rows": tr_rows,
        "train_resp_tokens": tr_resp_toks,
        "val_rows": val_rows,
        "val_prompt_tokens": sum(val_prompt_counts.values()),
        "val_resp_tokens": sum(val_resp_counts.values()),
        "resp_weight": args.resp_weight,
        "pinned_count": len(pinned),
        "comparison": {},
    }

    prompt_maps = {
        32768: torch.load(args.prompt_map_32k, map_location="cpu", weights_only=False)
        if pathlib.Path(args.prompt_map_32k).exists() else None,
        65536: torch.load(args.prompt_map_64k, map_location="cpu", weights_only=False)
        if pathlib.Path(args.prompt_map_64k).exists() else None,
    }

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ranked = sorted(tr_counts.items(), key=lambda kv: (-kv[1], kv[0]))

    for sz in args.sizes:
        sel = set(pinned)
        for tid, _ in ranked:
            if len(sel) >= sz:
                break
            sel.add(tid)
        for tid in range(vocab_size):
            if len(sel) >= sz:
                break
            sel.add(tid)
        hot = sorted(sel)
        label = {32768: "32k", 65536: "64k"}.get(sz, str(sz))
        out_p = out_dir / f"qwen38_27b_onpolicy_{label}.pt"
        torch.save(torch.tensor(hot, dtype=torch.int64), out_p)

        onp_set = set(hot)
        entry = {
            "onpolicy_map_path": str(out_p),
            "onpolicy_val_resp_cov_pct": _cov(val_resp_counts, onp_set),
            "onpolicy_val_prompt_cov_pct": _cov(val_prompt_counts, onp_set),
        }
        pm = prompt_maps.get(sz)
        if pm is not None:
            pm_set = set(int(x) for x in pm.tolist())
            entry["prompt_only_val_resp_cov_pct"] = _cov(val_resp_counts, pm_set)
            entry["prompt_only_val_prompt_cov_pct"] = _cov(val_prompt_counts, pm_set)
            entry["resp_cov_delta_pct"] = round(
                entry["onpolicy_val_resp_cov_pct"] - entry["prompt_only_val_resp_cov_pct"], 4
            )
        audit["comparison"][label] = entry  # type: ignore[index]
        print(f"[onpolicy_map {label}] {json.dumps(entry)}", flush=True)

    ap_out = pathlib.Path(args.audit_json)
    ap_out.parent.mkdir(parents=True, exist_ok=True)
    ap_out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Saved audit to {ap_out}", flush=True)


if __name__ == "__main__":
    main()
