#!/usr/bin/env python3
"""Build pruned draft token maps (32K / 64K) for Qwen3.8-27B-FP8 from the 50K prompt pool.

Reads train prompts (44,055) and validation prompts (5,945), tokenizes via the target
chat template, pins essential special + single-byte/ASCII tokens, selects top-K most
frequent token IDs, sorts ascending into 1D int64 tensors saved with torch.save, and
computes held-out validation coverage stats.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from collections import Counter
from typing import Dict, Iterable, List, Set

import torch
from transformers import AutoTokenizer


def load_jsonl(path: pathlib.Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def tokenize_row(tokenizer, row: dict) -> tuple[List[int], bool]:
    """Tokenize one prompt row using apply_chat_template, falling back gracefully."""
    messages = row.get("messages", [])
    tools = row.get("tools") or None
    try:
        ids = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=True,
        )
        if isinstance(ids, dict):
            ids = ids.get("input_ids", [])
        return [int(x) for x in ids], False
    except Exception:
        parts = []
        if tools:
            parts.append(json.dumps(tools, ensure_ascii=False))
        for m in messages:
            parts.append(f"{m.get('role', '')}: {m.get('content', '')}")
        text = "\n".join(parts)
        return [int(x) for x in tokenizer.encode(text, add_special_tokens=True)], True


def collect_pinned_tokens(tokenizer, vocab_size: int) -> List[int]:
    """Guarantee special control tokens and basic single-byte / ASCII tokens are retained."""
    pinned: Set[int] = set()
    for tid in getattr(tokenizer, "all_special_ids", []) or []:
        if tid is not None and 0 <= int(tid) < vocab_size:
            pinned.add(int(tid))
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        val = getattr(tokenizer, attr, None)
        if val is not None and 0 <= int(val) < vocab_size:
            pinned.add(int(val))

    # First 256 vocab entries in Qwen2/3 BPE encode single-byte primitives + printable ASCII.
    for tid in range(min(256, vocab_size)):
        pinned.add(tid)

    # Also explicitly encode printable ASCII + whitespace tokens in case of custom byte mapping.
    for ch in ["\n", "\t", "\r", " "] + [chr(c) for c in range(32, 127)]:
        for tid in tokenizer.encode(ch, add_special_tokens=False):
            if 0 <= int(tid) < vocab_size:
                pinned.add(int(tid))

    return sorted(pinned)


def build_frequency_counter(
    tokenizer, rows: Iterable[dict], vocab_size: int
) -> tuple[Counter, int, int, int]:
    counts: Counter = Counter()
    total_tokens = 0
    fallback_rows = 0
    oob_tokens = 0
    for row in rows:
        ids, used_fallback = tokenize_row(tokenizer, row)
        if used_fallback:
            fallback_rows += 1
        total_tokens += len(ids)
        for tid in ids:
            if 0 <= tid < vocab_size:
                counts[tid] += 1
            else:
                oob_tokens += 1
    return counts, total_tokens, fallback_rows, oob_tokens


def select_hot_tokens(
    train_counts: Counter, pinned_ids: List[int], target_size: int, vocab_size: int
) -> List[int]:
    assert target_size <= vocab_size, f"{target_size} > {vocab_size}"
    assert len(pinned_ids) <= target_size, f"Too many pinned tokens: {len(pinned_ids)}"

    selected: Set[int] = set(pinned_ids)
    # Sort all observed training tokens by (-freq, token_id) for determinism.
    ranked = sorted(train_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    for tid, _ in ranked:
        if len(selected) >= target_size:
            break
        if 0 <= tid < vocab_size:
            selected.add(tid)

    # Pad deterministically if train_counts has fewer unique tokens than target_size.
    if len(selected) < target_size:
        for tid in range(vocab_size):
            if tid not in selected:
                selected.add(tid)
                if len(selected) >= target_size:
                    break

    hot_sorted = sorted(selected)
    assert len(hot_sorted) == target_size
    assert len(set(hot_sorted)) == target_size
    assert 0 <= hot_sorted[0] <= hot_sorted[-1] < vocab_size
    return hot_sorted


def compute_coverage(val_counts: Counter, hot_set: Set[int]) -> Dict[str, float | int]:
    total_occ = sum(val_counts.values())
    covered_occ = sum(cnt for tid, cnt in val_counts.items() if tid in hot_set)
    unique_total = len(val_counts)
    unique_covered = sum(1 for tid in val_counts if tid in hot_set)
    return {
        "val_total_tokens": int(total_occ),
        "val_covered_tokens": int(covered_occ),
        "val_token_occurrence_coverage_pct": round(100.0 * covered_occ / max(1, total_occ), 4),
        "val_unique_tokens": int(unique_total),
        "val_covered_unique_tokens": int(unique_covered),
        "val_unique_token_coverage_pct": round(100.0 * unique_covered / max(1, unique_total), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/data/models/Qwen/Qwen3.8-27B-FP8")
    parser.add_argument("--train-jsonl", default="/d/qwen38_27b_pr/pool_final/train.jsonl")
    parser.add_argument("--val-jsonl", default="/d/qwen38_27b_pr/pool_final/val.jsonl")
    parser.add_argument("--out-dir", default="/h/qwen38_27b_pr/token_maps")
    parser.add_argument(
        "--summary-json",
        default="/h/qwen38_27b_pr/results/p2a_token_map_coverage.json",
    )
    parser.add_argument("--sizes", nargs="+", type=int, default=[32768, 65536])
    args = parser.parse_args()

    t0 = time.time()
    cfg_data = json.loads((pathlib.Path(args.model_path) / "config.json").read_text(encoding="utf-8"))
    text_cfg = cfg_data.get("text_config", cfg_data)
    model_vocab_size = int(text_cfg.get("vocab_size", 0))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    vocab_size = model_vocab_size if model_vocab_size > 0 else len(tokenizer)
    print(
        f"[build_draft_token_map] model_vocab_size={model_vocab_size}, "
        f"len(tokenizer)={len(tokenizer)}, using vocab_size={vocab_size}",
        flush=True,
    )

    train_rows = load_jsonl(pathlib.Path(args.train_jsonl))
    val_rows = load_jsonl(pathlib.Path(args.val_jsonl))
    print(
        f"[build_draft_token_map] loaded train={len(train_rows)}, val={len(val_rows)}",
        flush=True,
    )

    pinned_ids = collect_pinned_tokens(tokenizer, vocab_size)
    print(f"[build_draft_token_map] pinned_ids={len(pinned_ids)}", flush=True)

    train_counts, train_total_tok, train_fallbacks, train_oob = build_frequency_counter(
        tokenizer, train_rows, vocab_size
    )
    print(
        f"[build_draft_token_map] train_tokens={train_total_tok}, unique={len(train_counts)}, "
        f"fallbacks={train_fallbacks}, oob={train_oob}",
        flush=True,
    )

    val_counts, val_total_tok, val_fallbacks, val_oob = build_frequency_counter(
        tokenizer, val_rows, vocab_size
    )
    print(
        f"[build_draft_token_map] val_tokens={val_total_tok}, unique={len(val_counts)}, "
        f"fallbacks={val_fallbacks}, oob={val_oob}",
        flush=True,
    )

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    size_labels = {32768: "32k", 65536: "64k"}
    results: Dict[str, dict] = {}
    for k in args.sizes:
        hot_ids = select_hot_tokens(train_counts, pinned_ids, k, vocab_size)
        hot_set = set(hot_ids)
        train_cov = compute_coverage(train_counts, hot_set)
        val_cov = compute_coverage(val_counts, hot_set)
        label = size_labels.get(k, str(k))
        out_path = out_dir / f"qwen38_27b_hot_{label}.pt"
        tensor = torch.tensor(hot_ids, dtype=torch.int64)
        torch.save(tensor, out_path)
        results[label] = {
            "target_size": k,
            "path": str(out_path),
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "min_id": int(hot_ids[0]),
            "max_id": int(hot_ids[-1]),
            "pinned_included_count": len(pinned_ids),
            "train_occurrence_coverage_pct": train_cov["val_token_occurrence_coverage_pct"],
            **val_cov,
        }
        print(
            f"[build_draft_token_map] saved {out_path} shape={list(tensor.shape)} "
            f"val_occ_cov={val_cov['val_token_occurrence_coverage_pct']}% "
            f"val_uniq_cov={val_cov['val_unique_token_coverage_pct']}%",
            flush=True,
        )

    summary = {
        "model_path": args.model_path,
        "vocab_size": vocab_size,
        "tokenizer_len": len(tokenizer),
        "train_jsonl": args.train_jsonl,
        "val_jsonl": args.val_jsonl,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_total_tokens": train_total_tok,
        "train_unique_tokens": len(train_counts),
        "train_template_fallbacks": train_fallbacks,
        "val_template_fallbacks": val_fallbacks,
        "pinned_token_count": len(pinned_ids),
        "elapsed_s": round(time.time() - t0, 2),
        "maps": results,
    }
    summary_path = pathlib.Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"[build_draft_token_map] wrote {summary_path} in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
