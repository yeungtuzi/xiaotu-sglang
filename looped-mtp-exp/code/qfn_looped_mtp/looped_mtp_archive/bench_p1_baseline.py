#!/usr/bin/env python3
"""Phase 1 baseline benchmark & MTP stage profiling script for Qwen-Flash-Next."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.request

_MTP_TIME_RE = re.compile(
    r"\[QFNMX_MTP_TIME\]\s+step=(\d+)\s+bs=(\d+)\s+"
    r"draft=([0-9.]+)ms\s+verify=([0-9.]+)ms\s+extend=([0-9.]+)ms\s+tot=([0-9.]+)ms"
)
_DECODE_BATCH_RE = re.compile(
    r"Decode batch,.*?accept len:\s*([0-9.]+),\s*accept rate:\s*([0-9.]+),\s*musa graph:\s*(True|False)"
)


def format_prompt_no_think(user_prompt: str) -> str:
    return (
        "<|im_start|>user\n"
        f"{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def build_sampling_params(temp: float, max_new_tokens: int, ignore_eos: bool = True) -> dict:
    sp = {
        "temperature": float(temp),
        "max_new_tokens": int(max_new_tokens),
        "min_new_tokens": int(max_new_tokens) if ignore_eos else 1,
        "ignore_eos": bool(ignore_eos),
    }
    if temp > 0.0:
        sp["top_p"] = 0.95
        sp["top_k"] = 20
    return sp


def post_generate_stream(
    port: int,
    prompt_text: str,
    temp: float,
    max_new_tokens: int,
    ignore_eos: bool = True,
    timeout: float = 180.0,
) -> dict:
    body = {
        "text": prompt_text,
        "sampling_params": build_sampling_params(temp, max_new_tokens, ignore_eos=ignore_eos),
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
    meta = {}
    last_text = ""
    last_output_ids = []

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

    pt = int(meta.get("prompt_tokens") or 0)
    ct = int(meta.get("completion_tokens") or 0)
    verify_ct = int(meta.get("spec_verify_ct") or 0)
    correct_drafts = int(meta.get("spec_num_correct_drafts") or 0)
    proposed_drafts = int(meta.get("spec_num_proposed_drafts") or 0)

    ttft_s = max(t_first - t_start, 1e-6)
    dec_span_s = max(t_last - t_first, 1e-6)
    wall_s = max(t_end - t_start, 1e-6)
    dec_tokens = max(ct - 1, 0)
    tpot_ms = (dec_span_s * 1e3 / dec_tokens) if dec_tokens > 0 else float("nan")
    req_decode_tps = (dec_tokens / dec_span_s) if dec_tokens > 0 else float("nan")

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
        "ttft_ms": ttft_s * 1e3,
        "dec_span_s": dec_span_s,
        "wall_s": wall_s,
        "tpot_ms": tpot_ms,
        "req_decode_tps": req_decode_tps,
        "text_preview": last_text[:120],
        "text": last_text,
        "output_ids": last_output_ids,
    }


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * p
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] * (hi - idx) + sorted_vals[hi] * (idx - lo)


def summarize_numbers(vals: list[float]) -> dict:
    if not vals:
        return {"count": 0}
    sv = sorted(vals)
    return {
        "count": len(vals),
        "median": round(statistics.median(sv), 4),
        "mean": round(statistics.mean(sv), 4),
        "p90": round(percentile(sv, 0.90), 4),
        "min": round(sv[0], 4),
        "max": round(sv[-1], 4),
    }


def read_log_slice(log_path: str | None, offset: int) -> tuple[str, int]:
    if not log_path or not os.path.exists(log_path):
        return "", offset
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        text = f.read()
        new_offset = f.tell()
    return text, new_offset


def get_file_size(path: str | None) -> int:
    if not path or not os.path.exists(path):
        return 0
    return os.path.getsize(path)


def audit_server_log_chunk(log_text: str) -> dict:
    graph_true = 0
    graph_false = 0
    accept_lens = []
    accept_rates = []
    errors = []
    for line in log_text.splitlines():
        m = _DECODE_BATCH_RE.search(line)
        if m:
            accept_lens.append(float(m.group(1)))
            accept_rates.append(float(m.group(2)))
            if m.group(3) == "True":
                graph_true += 1
            else:
                graph_false += 1
        if any(tok in line for tok in ("Traceback", "ERROR", "illegal memory", "fallback", "SIGABRT")):
            if "fused norm fallback" not in line and "fused combine fallback" not in line:
                errors.append(line.strip())
    total_g = graph_true + graph_false
    return {
        "decode_batches": total_g,
        "musa_graph_true": graph_true,
        "musa_graph_false": graph_false,
        "musa_graph_true_pct": round(100.0 * graph_true / total_g, 2) if total_g > 0 else None,
        "log_accept_len_mean": round(statistics.mean(accept_lens), 4) if accept_lens else None,
        "log_accept_rate_mean": round(statistics.mean(accept_rates), 4) if accept_rates else None,
        "error_lines_count": len(errors),
        "error_lines_sample": errors[:10],
    }


def run_wave(
    port: int,
    wave_items: list[dict],
    temp: float,
    max_new_tokens: int,
    ignore_eos: bool,
    timeout: float,
) -> dict:
    bs = len(wave_items)
    formatted = [format_prompt_no_think(item["prompt"]) for item in wave_items]

    def _call(idx: int) -> dict:
        res = post_generate_stream(
            port=port,
            prompt_text=formatted[idx],
            temp=temp,
            max_new_tokens=max_new_tokens,
            ignore_eos=ignore_eos,
            timeout=timeout,
        )
        res["id"] = wave_items[idx]["id"]
        res["category"] = wave_items[idx]["category"]
        return res

    t_wave0 = time.perf_counter()
    if bs == 1:
        results = [_call(0)]
    else:
        with ThreadPoolExecutor(max_workers=bs) as ex:
            results = list(ex.map(_call, range(bs)))
    t_wave1 = time.perf_counter()

    wave_wall_s = max(t_wave1 - t_wave0, 1e-6)
    first_chunk_min = min(r["t_first"] for r in results)
    last_chunk_max = max(r["t_last"] for r in results)
    wave_decode_span_s = max(last_chunk_max - first_chunk_min, 1e-6)
    wave_decode_tokens = sum(max(r["completion_tokens"] - 1, 0) for r in results)

    return {
        "bs": bs,
        "wave_wall_s": wave_wall_s,
        "wave_decode_span_s": wave_decode_span_s,
        "wave_decode_tokens": wave_decode_tokens,
        "results": results,
    }


def run_smoke(port: int, prompts: list[dict], timeout: float) -> dict:
    print("=== PHASE 1 SMOKE CHECK (temp=0.0 determinism + temp=0.6 sampling) ===", flush=True)
    p0 = prompts[0]
    p1 = prompts[3] if len(prompts) > 3 else prompts[0]
    f0 = format_prompt_no_think(p0["prompt"])
    f1 = format_prompt_no_think(p1["prompt"])

    r0_a = post_generate_stream(port, f0, 0.0, 32, ignore_eos=True, timeout=timeout)
    r0_b = post_generate_stream(port, f0, 0.0, 32, ignore_eos=True, timeout=timeout)
    det_match = (r0_a["text"] == r0_b["text"]) and (r0_a["output_ids"] == r0_b["output_ids"])
    print(
        f"  [temp=0.0] id={p0['id']} ct=({r0_a['completion_tokens']},{r0_b['completion_tokens']}) "
        f"verify_ct={r0_a['spec_verify_ct']} accept_len={r0_a['spec_accept_length']:.3f} "
        f"det_match={det_match} preview={r0_a['text_preview'][:80]!r}",
        flush=True,
    )
    assert r0_a["completion_tokens"] == 32, f"Expected 32 tokens, got {r0_a['completion_tokens']}"
    assert r0_a["spec_verify_ct"] > 0, "spec_verify_ct must be > 0 for NEXTN"
    assert det_match, "Non-deterministic temp=0.0 output!"

    r1 = post_generate_stream(port, f1, 0.6, 32, ignore_eos=True, timeout=timeout)
    print(
        f"  [temp=0.6] id={p1['id']} ct={r1['completion_tokens']} "
        f"verify_ct={r1['spec_verify_ct']} accept_len={r1['spec_accept_length']:.3f} "
        f"preview={r1['text_preview'][:80]!r}",
        flush=True,
    )
    assert r1["completion_tokens"] == 32, f"Expected 32 tokens at temp=0.6, got {r1['completion_tokens']}"
    assert r1["spec_verify_ct"] > 0, "spec_verify_ct must be > 0 at temp=0.6"

    for k in ("text", "output_ids"):
        r0_a.pop(k, None)
        r0_b.pop(k, None)
        r1.pop(k, None)

    return {
        "det_match": det_match,
        "temp0": r0_a,
        "temp06": r1,
    }


def aggregate_cell(waves: list[dict], log_audit: dict) -> dict:
    all_reqs = [r for w in waves for r in w["results"]]
    tot_ct = sum(r["completion_tokens"] for r in all_reqs)
    tot_pt = sum(r["prompt_tokens"] for r in all_reqs)
    tot_verify = sum(r["spec_verify_ct"] for r in all_reqs)
    tot_correct = sum(r["spec_num_correct_drafts"] for r in all_reqs)
    tot_proposed = sum(r["spec_num_proposed_drafts"] for r in all_reqs)
    tot_wall = sum(w["wave_wall_s"] for w in waves)
    tot_dec_toks = sum(w["wave_decode_tokens"] for w in waves)
    tot_dec_span = sum(w["wave_decode_span_s"] for w in waves)

    tpots = sorted(r["tpot_ms"] for r in all_reqs if not math.isnan(r["tpot_ms"]))
    ttfts = sorted(r["ttft_ms"] for r in all_reqs if not math.isnan(r["ttft_ms"]))

    mean_accept_len = (tot_ct / tot_verify) if tot_verify > 0 else float("nan")
    mean_accept_rate = (tot_correct / tot_proposed) if tot_proposed > 0 else float("nan")
    agg_e2e_tps = tot_ct / tot_wall if tot_wall > 0 else float("nan")
    agg_decode_tps = tot_dec_toks / tot_dec_span if tot_dec_span > 0 else float("nan")

    per_category = {}
    if waves and waves[0]["bs"] == 1:
        cats = sorted(set(r["category"] for r in all_reqs))
        for cat in cats:
            cr = [r for r in all_reqs if r["category"] == cat]
            c_ct = sum(r["completion_tokens"] for r in cr)
            c_vf = sum(r["spec_verify_ct"] for r in cr)
            c_cd = sum(r["spec_num_correct_drafts"] for r in cr)
            c_pd = sum(r["spec_num_proposed_drafts"] for r in cr)
            c_dt = sum(max(r["completion_tokens"] - 1, 0) for r in cr)
            c_ds = sum(r["dec_span_s"] for r in cr)
            c_tpots = [r["tpot_ms"] for r in cr if not math.isnan(r["tpot_ms"])]
            per_category[cat] = {
                "n_prompts": len(cr),
                "mean_accept_len": round(c_ct / c_vf, 4) if c_vf > 0 else None,
                "mean_accept_rate": round(c_cd / c_pd, 4) if c_pd > 0 else None,
                "decode_tps": round(c_dt / c_ds, 2) if c_ds > 0 else None,
                "mean_tpot_ms": round(statistics.mean(c_tpots), 2) if c_tpots else None,
            }

    trimmed_reqs = []
    for r in all_reqs:
        rc = dict(r)
        rc.pop("text", None)
        rc.pop("output_ids", None)
        trimmed_reqs.append(rc)

    return {
        "n_waves": len(waves),
        "n_requests": len(all_reqs),
        "total_prompt_tokens": tot_pt,
        "total_completion_tokens": tot_ct,
        "total_verify_ct": tot_verify,
        "mean_accept_len": round(mean_accept_len, 4),
        "mean_accept_rate": round(mean_accept_rate, 4),
        "agg_e2e_tps": round(agg_e2e_tps, 2),
        "agg_decode_tps": round(agg_decode_tps, 2),
        "per_req_decode_tps": round(agg_decode_tps / waves[0]["bs"], 2),
        "mean_tpot_ms": round(statistics.mean(tpots), 2) if tpots else None,
        "p50_tpot_ms": round(percentile(tpots, 0.50), 2) if tpots else None,
        "p90_tpot_ms": round(percentile(tpots, 0.90), 2) if tpots else None,
        "mean_ttft_ms": round(statistics.mean(ttfts), 2) if ttfts else None,
        "per_category": per_category,
        "log_audit": log_audit,
        "requests": trimmed_reqs,
    }


def run_e2e(
    port: int,
    prompts: list[dict],
    bs_list: list[int],
    temps: list[float],
    max_new_tokens: int,
    server_log: str | None,
    timeout: float,
) -> dict:
    print("\n=== PHASE 1 E2E BASELINE (clean, QFNMX_MTP_TIMER=0) ===", flush=True)
    # Warmup (not counted)
    _ = post_generate_stream(
        port, format_prompt_no_think(prompts[0]["prompt"]), 0.0, 32, ignore_eos=True, timeout=timeout
    )

    cells = []
    for temp in temps:
        for bs in bs_list:
            if bs == 8:
                waves_prompts = [prompts[:8], prompts[:8]]
            else:
                waves_prompts = [prompts[i : i + bs] for i in range(0, len(prompts), bs)]

            log_off = get_file_size(server_log)
            waves = []
            for wi, wp in enumerate(waves_prompts):
                w = run_wave(
                    port=port,
                    wave_items=wp,
                    temp=temp,
                    max_new_tokens=max_new_tokens,
                    ignore_eos=True,
                    timeout=timeout,
                )
                waves.append(w)
            time.sleep(0.2)
            log_chunk, _ = read_log_slice(server_log, log_off)
            audit = audit_server_log_chunk(log_chunk)
            summary = aggregate_cell(waves, audit)
            summary["temperature"] = temp
            summary["bs"] = bs
            cells.append(summary)

            print(
                f"  [temp={temp:.1f} bs={bs}] gamma={summary['mean_accept_len']:.3f} "
                f"accept_rate={summary['mean_accept_rate']:.3f} "
                f"agg_decode={summary['agg_decode_tps']:.2f} tok/s "
                f"e2e={summary['agg_e2e_tps']:.2f} tok/s "
                f"tpot={summary['mean_tpot_ms']:.2f} ms/tok "
                f"ttft={summary['mean_ttft_ms']:.1f} ms "
                f"graph_pct={audit['musa_graph_true_pct']}% err={audit['error_lines_count']}",
                flush=True,
            )
            if summary["per_category"]:
                for cat, cs in summary["per_category"].items():
                    print(
                        f"      cat={cat:4s} gamma={cs['mean_accept_len']:.3f} "
                        f"rate={cs['mean_accept_rate']:.3f} dec={cs['decode_tps']:.2f} tok/s "
                        f"tpot={cs['mean_tpot_ms']:.2f} ms",
                        flush=True,
                    )

    return {
        "mode": "e2e",
        "max_new_tokens": max_new_tokens,
        "temps": temps,
        "bs_list": bs_list,
        "cells": cells,
    }


def compute_loop_theory(
    gamma_base: float,
    k_steps: int,
    t_draft_single_ms: float,
    t_tot_ms: float,
) -> dict:
    """Compute theoretical max loop count R_max and break-even accept_len for R in {2,3,4}."""
    k_plus_1 = float(k_steps + 1)

    def _for_cost(dt_loop_ms: float, n_mtp_calls: int, label: str) -> dict:
        if dt_loop_ms <= 0 or gamma_base <= 0 or t_tot_ms <= 0:
            return {"label": label}
        # R_max assuming gamma can reach at most (K + 1):
        # (T_tot(1) + (R - 1) * n_mtp_calls * dt_loop_ms) / (K + 1) <= T_tot(1) / gamma_base
        r_max = 1.0 + ((k_plus_1 / gamma_base) - 1.0) * t_tot_ms / (n_mtp_calls * dt_loop_ms)
        req_gamma = {}
        for r in (2, 3, 4):
            g_req = gamma_base * (1.0 + (r - 1) * n_mtp_calls * dt_loop_ms / t_tot_ms)
            req_gamma[str(r)] = {
                "gamma_required": round(g_req, 4),
                "feasible_under_k_plus_1": bool(g_req <= k_plus_1),
                "extra_round_ms": round((r - 1) * n_mtp_calls * dt_loop_ms, 3),
                "extra_round_pct": round(100.0 * (r - 1) * n_mtp_calls * dt_loop_ms / t_tot_ms, 2),
            }
        return {
            "label": label,
            "dt_loop_ms": round(dt_loop_ms, 4),
            "n_mtp_calls_per_round": n_mtp_calls,
            "r_max": round(r_max, 3),
            "r_table": req_gamma,
        }

    return {
        "gamma_base": round(gamma_base, 4),
        "k_steps": k_steps,
        "max_possible_gamma": k_steps + 1,
        "conservative_full_all_k": _for_cost(t_draft_single_ms, k_steps, "full_layer_all_K_calls"),
        "conservative_draft_only_k_minus_1": _for_cost(
            t_draft_single_ms, max(k_steps - 1, 1), "full_layer_draft_only_K-1"
        ),
        "optimistic_dense_no_lmhead_no_kv_all_k": _for_cost(
            0.5 * t_draft_single_ms, k_steps, "dense_no_lmhead_all_K"
        ),
    }


def run_profile(
    port: int,
    prompts: list[dict],
    bs_list: list[int],
    max_new_tokens: int,
    spec_steps: int,
    server_log: str,
    e2e_results_path: str | None,
    timeout: float,
) -> dict:
    print("\n=== PHASE 1 STAGE TIMING PROFILE (QFNMX_MTP_TIMER=1) ===", flush=True)
    if not server_log or not os.path.exists(server_log):
        raise FileNotFoundError(f"Server log not found: {server_log}")

    e2e_gamma_by_bs = {}
    if e2e_results_path and os.path.exists(e2e_results_path):
        e2e_data = json.load(open(e2e_results_path, "r", encoding="utf-8"))
        for cell in e2e_data.get("cells", []):
            if abs(float(cell.get("temperature", -1.0)) - 0.0) < 1e-6:
                e2e_gamma_by_bs[int(cell["bs"])] = float(cell["mean_accept_len"])

    # Warmup
    _ = post_generate_stream(
        port, format_prompt_no_think(prompts[0]["prompt"]), 0.0, 32, ignore_eos=True, timeout=timeout
    )
    time.sleep(0.3)

    rows = []
    for bs in bs_list:
        wave_prompts = prompts[:bs]
        log_off = get_file_size(server_log)
        w = run_wave(
            port=port,
            wave_items=wave_prompts,
            temp=0.0,
            max_new_tokens=max_new_tokens,
            ignore_eos=True,
            timeout=timeout,
        )
        time.sleep(0.5)
        log_chunk, _ = read_log_slice(server_log, log_off)

        draft_list = []
        verify_list = []
        extend_list = []
        tot_list = []
        raw_steps = []
        for line in log_chunk.splitlines():
            m = _MTP_TIME_RE.search(line)
            if not m:
                continue
            step_id = int(m.group(1))
            step_bs = int(m.group(2))
            if step_bs != bs:
                continue
            d_ms = float(m.group(3))
            v_ms = float(m.group(4))
            e_ms = float(m.group(5))
            t_ms = float(m.group(6))
            raw_steps.append((step_id, d_ms, v_ms, e_ms, t_ms))

        # Drop first 2 matching steps per wave to remove warmup/transition spikes
        steady = raw_steps[2:] if len(raw_steps) > 4 else raw_steps[1:]
        for _, d_ms, v_ms, e_ms, t_ms in steady:
            draft_list.append(d_ms)
            verify_list.append(v_ms)
            extend_list.append(e_ms)
            tot_list.append(t_ms)

        draft_stats = summarize_numbers(draft_list)
        verify_stats = summarize_numbers(verify_list)
        extend_stats = summarize_numbers(extend_list)
        tot_stats = summarize_numbers(tot_list)

        t_draft_med = draft_stats.get("median", float("nan"))
        t_verify_med = verify_stats.get("median", float("nan"))
        t_extend_med = extend_stats.get("median", float("nan"))
        t_tot_med = tot_stats.get("median", float("nan"))

        k_draft_calls = max(spec_steps - 1, 1)
        t_draft_single_med = t_draft_med / k_draft_calls
        t_draft_round_med = t_draft_med + t_extend_med
        ratio_single_to_verify = (
            t_draft_single_med / t_verify_med if t_verify_med > 0 else float("nan")
        )
        ratio_draft_to_verify = (
            t_draft_med / t_verify_med if t_verify_med > 0 else float("nan")
        )
        round_draft_share = t_draft_round_med / t_tot_med if t_tot_med > 0 else float("nan")

        tot_ct = sum(r["completion_tokens"] for r in w["results"])
        tot_vf = sum(r["spec_verify_ct"] for r in w["results"])
        prof_gamma = (tot_ct / tot_vf) if tot_vf > 0 else float("nan")
        gamma_for_theory = e2e_gamma_by_bs.get(bs, prof_gamma)
        theory = compute_loop_theory(
            gamma_base=gamma_for_theory,
            k_steps=spec_steps,
            t_draft_single_ms=t_draft_single_med,
            t_tot_ms=t_tot_med,
        )

        row = {
            "bs": bs,
            "raw_matching_steps": len(raw_steps),
            "steady_steps": len(steady),
            "prof_gamma": round(prof_gamma, 4),
            "e2e_gamma": round(gamma_for_theory, 4),
            "draft_ms": draft_stats,
            "verify_ms": verify_stats,
            "extend_ms": extend_stats,
            "tot_ms": tot_stats,
            "T_draft_single_ms": round(t_draft_single_med, 4),
            "T_draft_round_ms": round(t_draft_round_med, 4),
            "T_verify_ms": round(t_verify_med, 4),
            "T_extend_ms": round(t_extend_med, 4),
            "T_tot_ms": round(t_tot_med, 4),
            "ratio_T_draft_single_to_T_verify": round(ratio_single_to_verify, 4),
            "ratio_T_draft_to_T_verify": round(ratio_draft_to_verify, 4),
            "round_draft_share_pct": round(100.0 * round_draft_share, 2),
            "loop_theory": theory,
        }
        rows.append(row)
        print(
            f"  [bs={bs}] steady={len(steady)}/{len(raw_steps)} "
            f"T_draft(2steps)={t_draft_med:.2f}ms (single={t_draft_single_med:.2f}ms) "
            f"T_verify={t_verify_med:.2f}ms T_extend={t_extend_med:.2f}ms "
            f"T_tot={t_tot_med:.2f}ms | single/verify={ratio_single_to_verify:.3f} "
            f"draft_round_share={100.0*round_draft_share:.1f}% "
            f"| R_max(full_all_K)={theory['conservative_full_all_k'].get('r_max')} "
            f"R_max(dense_0.5x)={theory['optimistic_dense_no_lmhead_no_kv_all_k'].get('r_max')}",
            flush=True,
        )

    return {
        "mode": "profile",
        "max_new_tokens": max_new_tokens,
        "spec_steps": spec_steps,
        "bs_list": bs_list,
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=31004)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--bs", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--temps", nargs="+", type=float, default=[0.0, 0.6])
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--spec-steps", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--mode", choices=["smoke", "e2e", "profile"], required=True)
    ap.add_argument("--server-log", default=None)
    ap.add_argument("--e2e-results", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(args.prompts, "r", encoding="utf-8") as f:
        prompts = json.load(f)

    if args.mode == "smoke":
        out = run_smoke(args.port, prompts, args.timeout)
    elif args.mode == "e2e":
        out = run_e2e(
            port=args.port,
            prompts=prompts,
            bs_list=args.bs,
            temps=args.temps,
            max_new_tokens=args.max_new_tokens,
            server_log=args.server_log,
            timeout=args.timeout,
        )
    else:
        out = run_profile(
            port=args.port,
            prompts=prompts,
            bs_list=args.bs,
            max_new_tokens=args.max_new_tokens,
            spec_steps=args.spec_steps,
            server_log=args.server_log,
            e2e_results_path=args.e2e_results,
            timeout=args.timeout,
        )

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"Saved results to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
