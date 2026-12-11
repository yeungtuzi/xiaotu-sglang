#!/usr/bin/env python3
"""Held-out 64-prompt SGLang TP=2 speculative decoding benchmark on val_1k.

Builds a deterministic, category-balanced 64-prompt subset from `val_1k` .pt shards
(sending exact tokenized `input_ids` so prompt formatting matches extraction 1:1),
verifies `ruler.py` determinism/causality/prefill-decode parity, and benchmarks
`BS=1` (first 24 prompts, balanced) and `BS=8` (all 64 prompts in 8 waves).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import hashlib
import json
import math
import os
import pathlib
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from typing import Any

_THIS_DIR = pathlib.Path(__file__).resolve().parent
_DISTILL_DIR = _THIS_DIR / "distill"
if str(_DISTILL_DIR) not in sys.path:
    sys.path.insert(0, str(_DISTILL_DIR))

from step3_stitch_and_verify import stop_tp2_server, wait_server_healthy

_DECODE_BATCH_RE = re.compile(
    r"Decode batch,.*?accept len:\s*([0-9.]+),\s*accept rate:\s*([0-9.]+),\s*musa graph:\s*(True|False)"
)


def _hash_ids(ids: list[int]) -> str:
    raw = ",".join(str(x) for x in ids).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def build_val64_dataset(
    val_shards_dir: pathlib.Path,
    out_prompts: pathlib.Path,
    *,
    min_gen_len: int = 160,
    max_prompt_len: int = 1200,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select 64 category-balanced prompts from val_1k shards."""
    shard_files = sorted(glob.glob(str(val_shards_dir / "shard_*.pt")))
    if not shard_files:
        raise FileNotFoundError(f"No shard_*.pt found in {val_shards_dir}")

    import torch

    by_cat: dict[str, list[dict[str, Any]]] = {}
    global_idx = 0
    for sp in shard_files:
        payload = torch.load(sp, map_location="cpu")
        for s in payload.get("samples", []):
            ids = s["input_ids"].tolist()
            plen = int(s["prompt_len"])
            glen = len(ids) - plen
            if glen < min_gen_len or plen <= 0 or plen > max_prompt_len:
                global_idx += 1
                continue
            cat = str(s.get("category", "unknown"))
            src = str(s.get("source", "external"))
            by_cat.setdefault(cat, []).append(
                {
                    "id": f"{cat}_{src}_{global_idx}",
                    "category": cat,
                    "source": src,
                    "prompt_len": plen,
                    "orig_gen_len": glen,
                    "input_ids": [int(x) for x in ids[:plen]],
                }
            )
            global_idx += 1

    targets = {
        "code": 14,
        "math": 14,
        "reasoning": 14,
        "multiturn": 12,
        "tools": 10,
    }
    rng = random.Random(seed)
    chosen_by_cat: dict[str, list[dict[str, Any]]] = {}
    leftover_by_cat: dict[str, list[dict[str, Any]]] = {}

    for cat, pool in by_cat.items():
        priority = [x for x in pool if x["source"] in ("real_dsh", "agy_real")]
        others = [x for x in pool if x["source"] not in ("real_dsh", "agy_real")]
        rng.shuffle(priority)
        rng.shuffle(others)
        ordered = priority + others
        quota = targets.get(cat, 0)
        chosen_by_cat[cat] = ordered[:quota]
        leftover_by_cat[cat] = ordered[quota:]

    total_chosen = sum(len(v) for v in chosen_by_cat.values())
    if total_chosen < 64:
        # Fill any shortfall deterministically from the largest remaining categories
        cat_order = sorted(
            leftover_by_cat.keys(),
            key=lambda c: (-len(leftover_by_cat[c]), c),
        )
        while total_chosen < 64:
            added = False
            for cat in cat_order:
                if leftover_by_cat[cat]:
                    chosen_by_cat[cat].append(leftover_by_cat[cat].pop(0))
                    total_chosen += 1
                    added = True
                    if total_chosen == 64:
                        break
            if not added:
                break

    if total_chosen != 64:
        raise RuntimeError(
            f"Expected 64 qualifying prompts in {val_shards_dir}, found only {total_chosen}"
        )

    # Order first 32 items round-robin across the 5 target categories so BS=1[:32] is balanced.
    rr_cats = ["code", "math", "reasoning", "multiturn", "tools"]
    queues = {c: list(chosen_by_cat.get(c, [])) for c in rr_cats}
    for c, lst in chosen_by_cat.items():
        if c not in queues:
            queues[c] = list(lst)
            rr_cats.append(c)

    first32: list[dict[str, Any]] = []
    while len(first32) < 32:
        progressed = False
        for c in rr_cats:
            if queues.get(c):
                first32.append(queues[c].pop(0))
                progressed = True
                if len(first32) == 32:
                    break
        if not progressed:
            break

    rem32: list[dict[str, Any]] = []
    while any(queues.values()):
        for c in rr_cats:
            if queues.get(c):
                rem32.append(queues[c].pop(0))

    final_items = first32 + rem32
    assert len(final_items) == 64, f"Expected 64 items, got {len(final_items)}"

    out_prompts.parent.mkdir(parents=True, exist_ok=True)
    out_prompts.write_text(
        json.dumps(final_items, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    cat_counts = {}
    bs1_counts = {}
    for i, item in enumerate(final_items):
        cat_counts[item["category"]] = cat_counts.get(item["category"], 0) + 1
        if i < 32:
            bs1_counts[item["category"]] = bs1_counts.get(item["category"], 0) + 1
    print(
        f"[bench_val64] Built {out_prompts}: total={len(final_items)} "
        f"all_cats={cat_counts} first32_cats={bs1_counts}",
        flush=True,
    )
    return final_items


def _build_req_record(
    *,
    prompt_len_fallback: int,
    meta: dict[str, Any],
    last_text: str,
    last_output_ids: list[int],
    t_start: float,
    t_first: float,
    t_last: float,
    t_end: float,
    n_chunks: int,
    is_atomic: bool = False,
) -> dict[str, Any]:
    """Normalize streaming or atomic-batch /generate output into a uniform request record."""
    pt = int(meta.get("prompt_tokens") or prompt_len_fallback)
    ct = int(meta.get("completion_tokens") or len(last_output_ids))
    verify_ct = int(meta.get("spec_verify_ct") or 0)
    correct_drafts = int(meta.get("spec_num_correct_drafts") or 0)
    proposed_drafts = int(meta.get("spec_num_proposed_drafts") or 0)

    if is_atomic:
        r_wall = max(float(meta.get("e2e_latency") or (t_end - t_start)), 1e-6)
        ttft_ms: float | None = None
        dec_span_s = r_wall
        wall_s = r_wall
        dec_tokens = max(ct - 1, 0)
        tpot_ms = (r_wall * 1e3 / max(ct - 1, 1)) if ct > 0 else None
        req_decode_tps = (dec_tokens / r_wall) if dec_tokens > 0 else None
    else:
        ttft_s = max(t_first - t_start, 1e-6)
        dec_span_s = max(t_last - t_first, 1e-6)
        wall_s = max(t_end - t_start, 1e-6)
        dec_tokens = max(ct - 1, 0)
        ttft_ms = ttft_s * 1e3
        tpot_ms = (dec_span_s * 1e3 / dec_tokens) if dec_tokens > 0 else None
        req_decode_tps = (dec_tokens / dec_span_s) if dec_tokens > 0 else None

    accept_len = (
        float(meta["spec_accept_length"])
        if meta.get("spec_accept_length") is not None
        else (ct / verify_ct if verify_ct > 0 else float("nan"))
    )
    accept_rate = (
        float(meta["spec_accept_rate"])
        if meta.get("spec_accept_rate") is not None
        else (correct_drafts / proposed_drafts if proposed_drafts > 0 else float("nan"))
    )

    return {
        "t_start": t_start,
        "t_first": t_first,
        "t_last": t_last,
        "t_end": t_end,
        "n_chunks": n_chunks,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "spec_verify_ct": verify_ct,
        "spec_num_correct_drafts": correct_drafts,
        "spec_num_proposed_drafts": proposed_drafts,
        "spec_accept_length": accept_len,
        "spec_accept_rate": accept_rate,
        "ttft_ms": ttft_ms,
        "dec_span_s": dec_span_s,
        "wall_s": wall_s,
        "tpot_ms": tpot_ms,
        "req_decode_tps": req_decode_tps,
        "output_ids_sha256_16": _hash_ids(last_output_ids),
        "output_ids_head16": [int(x) for x in last_output_ids[:16]],
        "output_ids_tail16": [int(x) for x in last_output_ids[-16:]],
        "text_preview": last_text[:120],
    }


def post_generate_stream_ids(
    port: int,
    input_ids: list[int],
    max_new_tokens: int,
    *,
    timeout: float = 180.0,
) -> dict[str, Any]:
    body = {
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": int(max_new_tokens),
            "ignore_eos": False,
        },
        "stream": True,
        "return_logprob": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    t_first = None
    t_last = None
    n_chunks = 0
    meta: dict[str, Any] = {}
    last_text = ""
    last_output_ids: list[int] = []

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            t_last = now
            n_chunks += 1
            if "text" in obj:
                last_text = obj["text"]
            if "output_ids" in obj:
                last_output_ids = obj["output_ids"]
            if obj.get("meta_info"):
                meta = obj["meta_info"]

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    if t_last is None:
        t_last = t_end

    return _build_req_record(
        prompt_len_fallback=len(input_ids),
        meta=meta,
        last_text=last_text,
        last_output_ids=last_output_ids,
        t_start=t_start,
        t_first=t_first,
        t_last=t_last,
        t_end=t_end,
        n_chunks=n_chunks,
        is_atomic=False,
    )


def post_generate_atomic_batch_ids(
    port: int,
    batch_input_ids: list[list[int]],
    max_new_tokens: int,
    *,
    timeout: float = 180.0,
) -> list[dict[str, Any]]:
    """Submit an entire wave in one atomic POST /generate so SGLang prefills all requests together."""
    body = {
        "input_ids": batch_input_ids,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": int(max_new_tokens),
            "ignore_eos": False,
        },
        "stream": False,
        "return_logprob": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_obj = json.loads(resp.read().decode("utf-8"))
    t1 = time.perf_counter()

    if not isinstance(raw_obj, list) or len(raw_obj) != len(batch_input_ids):
        raise RuntimeError(
            f"Unexpected atomic batch response from /generate: type={type(raw_obj)} "
            f"len={len(raw_obj) if isinstance(raw_obj, list) else 'n/a'} expected={len(batch_input_ids)}"
        )

    out_records: list[dict[str, Any]] = []
    for i, item_resp in enumerate(raw_obj):
        out_records.append(
            _build_req_record(
                prompt_len_fallback=len(batch_input_ids[i]),
                meta=item_resp.get("meta_info") or {},
                last_text=item_resp.get("text") or "",
                last_output_ids=item_resp.get("output_ids") or [],
                t_start=t0,
                t_first=t0,
                t_last=t1,
                t_end=t1,
                n_chunks=1,
                is_atomic=True,
            )
        )
    return out_records


def _read_log_slice(log_path: str | None, offset: int) -> tuple[str, int]:
    if not log_path or not os.path.exists(log_path):
        return "", offset
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        txt = f.read()
        return txt, f.tell()


def _audit_log(log_text: str) -> dict[str, Any]:
    graph_true = 0
    graph_false = 0
    accept_lens: list[float] = []
    accept_rates: list[float] = []
    errors: list[str] = []
    for line in log_text.splitlines():
        m = _DECODE_BATCH_RE.search(line)
        if m:
            accept_lens.append(float(m.group(1)))
            accept_rates.append(float(m.group(2)))
            if m.group(3) == "True":
                graph_true += 1
            else:
                graph_false += 1
        if any(tok in line for tok in ("Traceback", "ERROR", "illegal memory", "fallback", "SIGABRT", "absent")):
            if "fused norm fallback" not in line and "fused combine fallback" not in line:
                errors.append(line.strip())
    tot = graph_true + graph_false
    return {
        "decode_batches": tot,
        "musa_graph_true": graph_true,
        "musa_graph_false": graph_false,
        "musa_graph_true_pct": round(100.0 * graph_true / tot, 2) if tot > 0 else None,
        "log_accept_len_mean": round(statistics.mean(accept_lens), 4) if accept_lens else None,
        "log_accept_rate_mean": round(statistics.mean(accept_rates), 4) if accept_rates else None,
        "error_lines_count": len(errors),
        "error_lines_sample": errors[:10],
    }


def _run_wave(
    port: int,
    wave_items: list[dict[str, Any]],
    max_new_tokens: int,
    timeout: float,
    atomic_batch: bool = False,
) -> dict[str, Any]:
    bs = len(wave_items)

    def _call(idx: int) -> dict[str, Any]:
        it = wave_items[idx]
        res = post_generate_stream_ids(
            port=port,
            input_ids=it["input_ids"],
            max_new_tokens=max_new_tokens,
            timeout=timeout,
        )
        res["id"] = it["id"]
        res["category"] = it["category"]
        res["source"] = it.get("source", "external")
        return res

    t0 = time.perf_counter()
    if bs == 1:
        results = [_call(0)]
        t1 = time.perf_counter()
        first_min = min(r["t_first"] for r in results)
        last_max = max(r["t_last"] for r in results)
        wave_wall_s = max(t1 - t0, 1e-6)
        wave_decode_span_s = max(last_max - first_min, 1e-6)
    elif atomic_batch:
        results = post_generate_atomic_batch_ids(
            port=port,
            batch_input_ids=[it["input_ids"] for it in wave_items],
            max_new_tokens=max_new_tokens,
            timeout=timeout,
        )
        for idx, it in enumerate(wave_items):
            results[idx]["id"] = it["id"]
            results[idx]["category"] = it["category"]
            results[idx]["source"] = it.get("source", "external")
        t1 = time.perf_counter()
        wave_wall_s = max(t1 - t0, 1e-6)
        wave_decode_span_s = wave_wall_s
    else:
        with ThreadPoolExecutor(max_workers=bs) as ex:
            results = list(ex.map(_call, range(bs)))
        t1 = time.perf_counter()
        first_min = min(r["t_first"] for r in results)
        last_max = max(r["t_last"] for r in results)
        wave_wall_s = max(t1 - t0, 1e-6)
        wave_decode_span_s = max(last_max - first_min, 1e-6)

    return {
        "bs": bs,
        "wave_wall_s": wave_wall_s,
        "wave_decode_span_s": wave_decode_span_s,
        "wave_decode_tokens": sum(max(r["completion_tokens"] - 1, 0) for r in results),
        "results": results,
    }


def _aggregate_cell(waves: list[dict[str, Any]], log_audit: dict[str, Any]) -> dict[str, Any]:
    all_reqs = [r for w in waves for r in w["results"]]
    tot_ct = sum(r["completion_tokens"] for r in all_reqs)
    tot_pt = sum(r["prompt_tokens"] for r in all_reqs)
    tot_vf = sum(r["spec_verify_ct"] for r in all_reqs)
    tot_cd = sum(r["spec_num_correct_drafts"] for r in all_reqs)
    tot_pd = sum(r["spec_num_proposed_drafts"] for r in all_reqs)
    tot_wall = sum(w["wave_wall_s"] for w in waves)
    tot_dec_toks = sum(w["wave_decode_tokens"] for w in waves)
    tot_dec_span = sum(w["wave_decode_span_s"] for w in waves)

    tpots = sorted(r["tpot_ms"] for r in all_reqs if r["tpot_ms"] is not None and not math.isnan(r["tpot_ms"]))
    ttfts = sorted(r["ttft_ms"] for r in all_reqs if r["ttft_ms"] is not None and not math.isnan(r["ttft_ms"]))

    per_category: dict[str, Any] = {}
    for cat in sorted(set(r["category"] for r in all_reqs)):
        cr = [r for r in all_reqs if r["category"] == cat]
        c_ct = sum(r["completion_tokens"] for r in cr)
        c_vf = sum(r["spec_verify_ct"] for r in cr)
        c_cd = sum(r["spec_num_correct_drafts"] for r in cr)
        c_pd = sum(r["spec_num_proposed_drafts"] for r in cr)
        c_dt = sum(max(r["completion_tokens"] - 1, 0) for r in cr)
        c_ds = sum(r["dec_span_s"] for r in cr)
        per_category[cat] = {
            "n_prompts": len(cr),
            "total_completion_tokens": c_ct,
            "total_verify_ct": c_vf,
            "mean_accept_len": round(c_ct / c_vf, 4) if c_vf > 0 else None,
            "mean_accept_rate": round(c_cd / c_pd, 4) if c_pd > 0 else None,
            "decode_tps": round(c_dt / c_ds, 2) if (waves[0]["bs"] == 1 and c_ds > 0) else None,
        }

    mean_accept_len = (tot_ct / tot_vf) if tot_vf > 0 else float("nan")
    mean_accept_rate = (tot_cd / tot_pd) if tot_pd > 0 else float("nan")
    agg_e2e_tps = tot_ct / tot_wall if tot_wall > 0 else float("nan")
    agg_decode_tps = tot_dec_toks / tot_dec_span if tot_dec_span > 0 else float("nan")

    return {
        "bs": waves[0]["bs"] if waves else 0,
        "temperature": 0.0,
        "n_waves": len(waves),
        "n_requests": len(all_reqs),
        "total_prompt_tokens": tot_pt,
        "total_completion_tokens": tot_ct,
        "total_verify_ct": tot_vf,
        "mean_accept_len": round(mean_accept_len, 4),
        "mean_accept_rate": round(mean_accept_rate, 4),
        "agg_e2e_tps": round(agg_e2e_tps, 2),
        "agg_decode_tps": round(agg_decode_tps, 2),
        "mean_tpot_ms": round(statistics.mean(tpots), 2) if tpots else None,
        "mean_ttft_ms": round(statistics.mean(ttfts), 2) if ttfts else None,
        "per_category": per_category,
        "log_audit": log_audit,
        "requests": all_reqs,
    }


def run_benchmark(
    *,
    port: int,
    prompts_path: pathlib.Path,
    server_log: str | None,
    out_path: pathlib.Path,
    bs1_count: int = 24,
    skip_bs1: bool = False,
    skip_bs8: bool = False,
    atomic_batch: bool = False,
    max_new_tokens: int = 256,
    timeout: float = 180.0,
) -> dict[str, Any]:
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    if len(prompts) < 64:
        raise ValueError(f"Expected 64 prompts in {prompts_path}, got {len(prompts)}")

    # Warmup
    _ = post_generate_stream_ids(port, prompts[0]["input_ids"], 32, timeout=timeout)

    cells = []
    schedule: list[tuple[int, list[list[dict[str, Any]]]]] = []
    if not skip_bs1:
        # Cell 1: BS=1 on first bs1_count prompts
        bs1_waves_prompts = [[p] for p in prompts[:bs1_count]]
        schedule.append((1, bs1_waves_prompts))
    if not skip_bs8:
        # Cell 2: BS=8 across all 64 prompts in 8 distinct waves
        bs8_waves_prompts = [prompts[i : i + 8] for i in range(0, 64, 8)]
        schedule.append((8, bs8_waves_prompts))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    for bs, wave_list in schedule:
        off = os.path.getsize(server_log) if (server_log and os.path.exists(server_log)) else 0
        waves = [
            _run_wave(
                port,
                wp,
                max_new_tokens=max_new_tokens,
                timeout=timeout,
                atomic_batch=atomic_batch,
            )
            for wp in wave_list
        ]
        time.sleep(0.2)
        chunk, _ = _read_log_slice(server_log, off)
        audit = _audit_log(chunk)
        cell = _aggregate_cell(waves, audit)
        cells.append(cell)
        out_obj = {
            "prompts_path": str(prompts_path),
            "max_new_tokens": max_new_tokens,
            "bs1_count": bs1_count,
            "cells": cells,
        }
        out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"[val64 bs={bs} n={cell['n_requests']}] gamma={cell['mean_accept_len']:.4f} "
            f"rate={cell['mean_accept_rate']:.4f} agg_decode={cell['agg_decode_tps']:.2f} tok/s "
            f"e2e={cell['agg_e2e_tps']:.2f} tok/s graph_pct={audit['musa_graph_true_pct']}% "
            f"err={audit['error_lines_count']} per_cat={ {k: v['mean_accept_len'] for k, v in cell['per_category'].items()} }",
            flush=True,
        )

    out_obj = {
        "prompts_path": str(prompts_path),
        "max_new_tokens": max_new_tokens,
        "bs1_count": bs1_count,
        "cells": cells,
    }
    print(f"[val64] Saved results to {out_path}", flush=True)
    return out_obj


def launch_and_eval(args: argparse.Namespace) -> int:
    stop_tp2_server(args.port)
    srv_log = pathlib.Path(f"/h/looped_mtp/val64_{args.tag}.log")
    out_json = pathlib.Path(f"/h/looped_mtp/results/val64_{args.tag}.json")
    srv_log.unlink(missing_ok=True)
    out_json.unlink(missing_ok=True)

    env = os.environ.copy()
    env.update(
        {
            "MUSA_VISIBLE_DEVICES": env.get("MUSA_VISIBLE_DEVICES", "0,1"),
            "PORT": str(args.port),
            "SPEC_STEPS": str(args.spec_steps),
            "SPEC_DRAFT_TOKENS": str(args.spec_steps + 1),
            "QFNMX_MTP_TIMER": "0",
            "LOG_FILE": str(srv_log),
        }
    )
    if args.draft_model_path:
        env.update(
            {
                "DRAFT_MODEL_PATH": str(args.draft_model_path),
                "MTP_LOOP_STEPS": str(args.loop_steps),
                "MTP_LOOP_MODE": args.loop_mode,
                "MTP_LOOP_GATE_TYPE": args.gate_type,
                "MTP_USE_SELF_QUERY": "1" if args.use_self_query else "0",
                "MTP_SELF_QUERY_RANK": str(args.self_query_rank),
                "MTP_LOOP_MIX_MODE": args.mix_mode,
                "MTP_HALT_BIAS_INIT": str(args.halt_bias_init),
                "MTP_LOOP_EXTEND": "0" if args.disable_loop_extend else "1",
            }
        )
        if args.loop_active_steps is not None:
            env["MTP_LOOP_ACTIVE_STEPS"] = str(args.loop_active_steps)
        if args.round_ffn_size is not None:
            env["MTP_ROUND_FFN_SIZE"] = str(args.round_ffn_size)
        if args.round_ffn_layers is not None:
            env["MTP_ROUND_FFN_LAYERS"] = str(args.round_ffn_layers)
        if args.round_attn_lora_rank is not None:
            env["MTP_ROUND_ATTN_LORA_RANK"] = str(args.round_attn_lora_rank)
    else:
        for k in (
            "DRAFT_MODEL_PATH",
            "MTP_LOOP_STEPS",
            "MTP_LOOP_MODE",
            "MTP_LOOP_GATE_TYPE",
            "MTP_USE_SELF_QUERY",
            "MTP_SELF_QUERY_RANK",
            "MTP_LOOP_MIX_MODE",
            "MTP_HALT_BIAS_INIT",
            "MTP_LOOP_EXTEND",
            "MTP_LOOP_ACTIVE_STEPS",
            "MTP_ROUND_FFN_SIZE",
            "MTP_ROUND_FFN_LAYERS",
            "MTP_ROUND_ATTN_LORA_RANK",
        ):
            env.pop(k, None)

    proc = subprocess.Popen(["bash", "/h/looped_mtp/launch_tp2_exp.sh"], env=env)
    try:
        wait_server_healthy(args.port, srv_log)
        print(f"[val64:{args.tag}] Server healthy; running ruler.py...", flush=True)
        subprocess.run(
            [
                sys.executable,
                "/h/ruler.py",
                "--ids",
                "/h/probe/ids_src.json",
                "--len",
                "51",
                "60",
                "--port",
                str(args.port),
            ],
            check=True,
        )
        run_benchmark(
            port=args.port,
            prompts_path=args.prompts,
            server_log=str(srv_log),
            out_path=out_json,
            bs1_count=args.bs1_count,
            skip_bs1=args.skip_bs1,
            skip_bs8=args.skip_bs8,
            atomic_batch=args.atomic_batch,
            max_new_tokens=args.max_new_tokens,
            timeout=args.timeout,
        )
    finally:
        stop_tp2_server(args.port)
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Held-out 64-prompt val_1k TP=2 benchmark.")
    ap.add_argument("--build-dataset", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--launch-and-eval", action="store_true")
    ap.add_argument(
        "--val-shards",
        type=pathlib.Path,
        default=pathlib.Path("/d/looped_mtp_pool50k/shards/val_1k"),
    )
    ap.add_argument(
        "--prompts",
        type=pathlib.Path,
        default=pathlib.Path("/h/looped_mtp/prompts_val64.json"),
    )
    ap.add_argument("--out-prompts", type=pathlib.Path, default=None)
    ap.add_argument("--port", type=int, default=31004)
    ap.add_argument("--spec-steps", type=int, default=6)
    ap.add_argument("--bs1-count", type=int, default=24)
    ap.add_argument("--skip-bs1", action="store_true")
    ap.add_argument("--skip-bs8", action="store_true")
    ap.add_argument("--atomic-batch", action="store_true")
    ap.add_argument("--max-prompt-len", type=int, default=1200)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--server-log", default=None)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--draft-model-path", default="")
    ap.add_argument("--tag", default="exp")
    ap.add_argument("--loop-steps", type=int, default=1)
    ap.add_argument(
        "--loop-mode",
        choices=["dense_shared", "ffn", "full", "dual_full", "dense_heavy_attn", "dense_heavy_ffn"],
        default="dense_shared",
    )
    ap.add_argument("--gate-type", choices=["static", "dynamic_sb"], default="dynamic_sb")
    ap.add_argument("--use-self-query", action="store_true")
    ap.add_argument("--self-query-rank", type=int, default=640)
    ap.add_argument("--mix-mode", choices=["hidden", "logits", "probs"], default="hidden")
    ap.add_argument("--halt-bias-init", type=float, default=1.5)
    ap.add_argument("--round-ffn-size", type=int, default=None)
    ap.add_argument("--round-ffn-layers", type=int, default=None)
    ap.add_argument("--round-attn-lora-rank", type=int, default=None)
    ap.add_argument("--disable-loop-extend", action="store_true")
    ap.add_argument("--loop-active-steps", type=str, default=None)
    args = ap.parse_args()

    if args.build_dataset:
        out_p = args.out_prompts if args.out_prompts is not None else args.prompts
        build_val64_dataset(
            args.val_shards,
            out_p,
            max_prompt_len=args.max_prompt_len,
        )
    if args.run:
        if args.out is None:
            raise SystemExit("--out is required with --run")
        run_benchmark(
            port=args.port,
            prompts_path=args.prompts,
            server_log=args.server_log,
            out_path=args.out,
            bs1_count=args.bs1_count,
            skip_bs1=args.skip_bs1,
            skip_bs8=args.skip_bs8,
            atomic_batch=args.atomic_batch,
            max_new_tokens=args.max_new_tokens,
            timeout=args.timeout,
        )
    if args.launch_and_eval:
        return launch_and_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
