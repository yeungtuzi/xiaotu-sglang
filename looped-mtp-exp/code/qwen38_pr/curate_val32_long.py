#!/usr/bin/env python3
"""Curate 32 diverse 1K–4K long-context evaluation prompts for Qwen3.8-27B Phase 4 testing.

Builds from held-out `val.jsonl` (`idx >= 1000`, disjoint from `val_1k`!) so long-context eval
is never leaked into training or val_1k tuning. Uses long single prompts and stitched multi-turn
conversations spanning reasoning, math, code, multiturn, and tools between 1,000 and 3,800 tokens.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import pathlib
import random

from transformers import AutoTokenizer


def _format_prompt_ids(tok, msgs: list[dict], tools=None) -> list[int]:
    kwargs = {"tokenize": True, "add_generation_prompt": True, "enable_thinking": False}
    if tools:
        kwargs["tools"] = tools
    try:
        ids = tok.apply_chat_template(msgs, **kwargs)
    except Exception:
        kwargs.pop("tools", None)
        ids = tok.apply_chat_template(msgs, **kwargs)
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    return [int(x) for x in ids]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-jsonl", type=pathlib.Path, default=pathlib.Path("/d/qwen38_27b_pr/pool_final/val.jsonl"))
    ap.add_argument("--model-path", default="/data/models/Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--out-json", type=pathlib.Path, default=pathlib.Path("/h/qwen38_27b_pr/prompts_val32_long_1k_4k.json"))
    ap.add_argument("--target-count", type=int, default=32)
    ap.add_argument("--min-len", type=int, default=1000)
    ap.add_argument("--max-len", type=int, default=3800)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    rng = random.Random(args.seed)

    # Use held-out tail idx >= 1000 so it is disjoint from val_1k
    by_cat: dict[str, list[tuple[int, dict, list[int]]]] = defaultdict(list)
    with args.val_jsonl.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx < 1000:
                continue
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ids = _format_prompt_ids(tok, rec["messages"], rec.get("tools"))
            by_cat[str(rec.get("category", "reasoning"))].append((idx, rec, ids))

    chosen: list[dict] = []
    used_ids: set[int] = set()
    cats = ["reasoning", "code", "math", "multiturn", "tools"]

    # 1) First pick existing naturally long prompts >= min_len
    for cat in cats:
        long_rows = [x for x in by_cat[cat] if args.min_len <= len(x[2]) <= args.max_len]
        rng.shuffle(long_rows)
        for idx, rec, ids in long_rows[:3]:
            used_ids.add(idx)
            chosen.append(
                {
                    "id": f"long_{cat}_{idx}",
                    "category": cat,
                    "source": str(rec.get("source", "external")),
                    "prompt_len": len(ids),
                    "input_ids": ids,
                }
            )

    # 2) Fill remaining slots up to target_count across 1.2K..3.6K buckets by stitching multi-turn history
    bucket_targets = [1200, 1800, 2500, 3300]
    for cat_i in range(args.target_count * 4):
        if len(chosen) >= args.target_count:
            break
        cat = cats[cat_i % len(cats)]
        target_toks = bucket_targets[len(chosen) % len(bucket_targets)]
        pool = [x for x in by_cat[cat] if x[0] not in used_ids and 150 <= len(x[2]) <= 1700]
        if len(pool) < 2:
            continue
        rng.shuffle(pool)

        msgs: list[dict] = []
        tools = None
        first_idx = pool[0][0]
        cur_src = str(pool[0][1].get("source", "external"))
        used_local: list[int] = []
        for idx, rec, _ in pool[:6]:
            if tools is None and rec.get("tools"):
                tools = rec["tools"]
            # Append user turns separated by concise assistant ack to preserve valid role alternation
            for m in rec["messages"]:
                if m["role"] == "system":
                    if not msgs:
                        msgs.append(m)
                    continue
                if msgs and msgs[-1]["role"] == "user" and m["role"] == "user":
                    msgs.append({"role": "assistant", "content": "Understood, please share the next constraint or problem."})
                msgs.append(m)
            used_local.append(idx)
            cand_ids = _format_prompt_ids(tok, msgs, tools)
            if len(cand_ids) >= target_toks:
                break

        # Ensure last turn is user
        while msgs and msgs[-1]["role"] != "user":
            msgs.pop()
        if not msgs:
            continue
        final_ids = _format_prompt_ids(tok, msgs, tools)
        if args.min_len <= len(final_ids) <= args.max_len:
            for u in used_local:
                used_ids.add(u)
            chosen.append(
                {
                    "id": f"long_stitch_{cat}_{first_idx}",
                    "category": cat,
                    "source": cur_src,
                    "prompt_len": len(final_ids),
                    "input_ids": final_ids,
                }
            )

    chosen = chosen[: args.target_count]
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(chosen, ensure_ascii=False) + "\n", encoding="utf-8")
    lens = sorted(x["prompt_len"] for x in chosen)
    print(
        f"[curate_val32_long] wrote {len(chosen)} prompts to {args.out_json}: "
        f"min={lens[0]}, p50={lens[len(lens)//2]}, max={lens[-1]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
