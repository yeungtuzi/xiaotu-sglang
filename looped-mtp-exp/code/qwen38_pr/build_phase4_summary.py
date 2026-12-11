#!/usr/bin/env python3
"""Aggregate Phase 4 acceptance results into results/phase4_acceptance_summary.json.

Read-only w.r.t. results/p4_*.json: every input is opened with mode "r" and no
input file is ever rewritten.  The only write targets are
  results/phase4_acceptance_summary.json          (overwritten)
  results/phase4_acceptance_summary.json.bak_<UTC stamp>  (backup of the previous one)

Pure standard library, Python 3.10+.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"
SUMMARY_PATH = RESULTS_DIR / "phase4_acceptance_summary.json"

# ---------------------------------------------------------------------------
# Case catalogue.  scope: smoke | short | long
# ---------------------------------------------------------------------------
SMOKE_CASES = [
    "p4_smoke_ctrl_fp8_k5_m16",
    "p4_smoke_ctrl_bf16_k5_m16",
    "p4_smoke_ctrl_k6_m16",
    "p4_smoke_prv2_s0_k5_m16",
    "p4_smoke_prv2_leaf_k5_m16",
    "p4_smoke_prv2_exp_k5_m16",
]
SHORT_CASES = [
    "p4_mat_ctrl_64k_k5_m16",
    "p4_mat_ctrl_64k_k6_m16",
    "p4_mat_prv2_64k_k5_m16",
    "p4_mat_ctrl_32k_k5_m16",
    "p4_mat_ctrl_32k_fp8_k5_m16",   # optional
    "p4_mat_ctrl_32k_bf16_k5_m16",  # optional
]
LONG_CASES = [
    "p4_long_native_64k_k5_m16",
    "p4_long_ctrl_64k_k5_m16",
    "p4_long_ctrl_64k_k6_m16",
    "p4_long_prv2_64k_k5_m16",
]
# Expected to be absent in the current snapshot; reported as MISSING, never fatal.
OPTIONAL_SHORT = {
    "p4_mat_ctrl_32k_fp8_k5_m16",
    "p4_mat_ctrl_32k_bf16_k5_m16",
}
# Cases known to have hit the watchdog: their status is forced, not inferred.
FORCED_STATUS = {
    "p4_mat_ctrl_32k_k5_m16": "watchdog_timeout",
}
HARDWARE_STATE = {"FREE_GPUS": 8, "shm_clean": True}

# Tolerances for the mechanical gate checks.
GRAPH_PCT_TARGET = 100.0
FLOAT_EPS = 1e-9


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def first(d, keys, default=None):
    """Return the first present, non-None value among keys."""
    if not isinstance(d, dict):
        return default
    if isinstance(keys, str):
        keys = (keys,)
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def get_num(d, keys):
    v = first(d, keys)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def load_case(stem):
    """Load results/<stem>.json (read-only), or None when the file does not exist."""
    p = RESULTS_DIR / (stem + ".json")
    if not p.is_file():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_build(fn, stem, data):
    """Run a per-case builder; a parse failure yields a MISSING gate with the error, never a crash."""
    try:
        return fn(stem, data), None
    except Exception as exc:  # noqa: BLE001 - keep the aggregator running over the other cases
        return None, "%s: %s" % (type(exc).__name__, exc)


def parse_ruler(ruler):
    """Extract verdict and C1/C2/C3 from the ruler block (key names vary by version)."""
    ruler = ruler if isinstance(ruler, dict) else {}
    verdict = first(ruler, ["verdict", "ruler_verdict"])
    if isinstance(verdict, str):
        verdict = verdict.strip().upper()
    if verdict is None:
        passed = first(ruler, ["passed"])
        if isinstance(passed, bool):
            verdict = "PASS" if passed else "FAIL"
    raw = first(ruler, ["raw_output"], "") or ""
    if verdict is None and raw:
        m = re.search(r"VERDICT:\s*(PASS|FAIL)", raw)
        verdict = m.group(1) if m else None

    c1 = get_num(ruler, ["c1_max_abs", "C1", "c1"])
    c2 = get_num(ruler, ["c2_max_abs", "C2", "c2"])
    c3 = get_num(ruler, ["c3_max_abs", "C3", "c3"])
    c3_variants = [v for k, v in ruler.items() if isinstance(k, str) and k.startswith("C3_")]
    c3_detail = {}
    if c3_variants:
        c3 = max(abs(v) for v in c3_variants if isinstance(v, (int, float)))
        c3_detail = {k: v for k, v in ruler.items() if k.startswith("C3_")}
    elif raw:
        # Fallback: parse the "汇总" JSON block for {"C1":..,"C2":..,"C3_50":..}.
        m = re.search(r"\{\s*\"C1\".*?\}", raw, re.S)
        if m:
            try:
                blk = json.loads(m.group(0))
                c1 = blk.get("C1", c1)
                c2 = blk.get("C2", c2)
                c3v = [v for k, v in blk.items() if k.startswith("C3")]
                c3_detail = {k: v for k, v in blk.items() if k.startswith("C3")}
                if c3v:
                    c3 = max(abs(v) for v in c3v if isinstance(v, (int, float)))
            except (ValueError, TypeError):
                pass
    counts = {}
    for k, v in (("C1", c1), ("C2", c2)):
        counts["%s_zero" % k.lower()] = (v is not None and abs(v) <= FLOAT_EPS)
    if c3 is not None:
        counts["c3_zero"] = abs(c3) <= FLOAT_EPS
    return {
        "verdict": verdict,
        "c1_max_abs": c1,
        "c2_max_abs": c2,
        "c3_max_abs": c3,
        "c3_detail": c3_detail,
        "zero_counts": counts,
        "returncode": first(ruler, ["returncode"]),
    }


def norm_bs_results(raw):
    """Normalise bs_results (dict keyed by BS string, or list of dicts) into dict[str, dict]."""
    out = {}
    if isinstance(raw, dict):
        for bs, r in raw.items():
            if not isinstance(r, dict):
                continue
            out[str(bs)] = {
                "agg_tok_s": get_num(r, ["agg_tok_s"]),
                "per_req_tok_s_mean": get_num(r, ["per_req_tok_s_mean"]),
                "p50_e2e_s": get_num(r, ["p50_e2e_s"]),
                "gamma": get_num(r, ["gamma"]),
                "musa_graph_true_pct": get_num(r, ["musa_graph_true_pct"]),
                "num_prompts_sent": get_num(r, ["num_prompts_sent"]),
                "num_prompts_ok": get_num(r, ["num_prompts_ok"]),
                "ok": r.get("ok"),
                "http_errors_count": get_num(r, ["http_errors_count"]),
                "error_lines_count": get_num(r, ["error_lines_count"]),
            }
    elif isinstance(raw, list):
        for r in raw:
            if isinstance(r, dict) and r.get("bs") is not None:
                out[str(r["bs"])] = norm_bs_results({str(r["bs"]): r})[str(r["bs"])]
    return out


def all_prompts_failed(bs_block):
    sent = bs_block.get("num_prompts_sent")
    ok = bs_block.get("num_prompts_ok")
    return sent is not None and ok is not None and sent > 0 and ok == 0


# ---------------------------------------------------------------------------
# Smoke
# ---------------------------------------------------------------------------
def build_smoke(stem, data):
    """Smoke JSON in this snapshot carries `decode` + `log_audit` (no per-BS block)."""
    decode = data.get("decode") if isinstance(data.get("decode"), dict) else {}
    log_audit = data.get("log_audit") if isinstance(data.get("log_audit"), dict) else {}
    raw_bs = data.get("bs_results")
    source = "bs_results" if raw_bs is not None else ("decode+log_audit" if decode else "unknown")
    if raw_bs is not None:
        bs_results = norm_bs_results(raw_bs)
        agg = max((b["agg_tok_s"] or 0) for b in bs_results.values()) if bs_results else None
        gamma = get_num(decode, ["gamma"]) or (
            max((b["gamma"] or 0) for b in bs_results.values()) if bs_results else None)
    else:
        bs_results = {}
        agg = get_num(decode, ["agg_tok_s"])
        gamma = get_num(decode, ["gamma"])
    graph_pct = get_num(log_audit, ["musa_graph_true_pct"])
    http_err = 0 if raw_bs is not None else get_num(decode, ["http_errors_count"])
    if raw_bs is not None:
        http_err = sum(b["http_errors_count"] or 0 for b in bs_results.values())
    log_err = get_num(log_audit, ["error_lines_count"])
    return {
        "source_fields": source,
        "boot_wait_s": get_num(data, ["boot_wait_s"]),
        "ruler_verdict": parse_ruler(data.get("ruler"))["verdict"],
        "ruler": parse_ruler(data.get("ruler")),
        "num_prompts": get_num(decode, ["num_prompts"]),
        "max_new_tokens": get_num(decode, ["max_new_tokens"]),
        "agg_tok_s": agg,
        "gamma": gamma,
        "p50_e2e_s": get_num(decode, ["p50_e2e_s"]),
        "musa_graph_true_pct": graph_pct,
        "graph_true": get_num(log_audit, ["graph_true"]),
        "graph_false": get_num(log_audit, ["graph_false"]),
        "http_errors_count": http_err,
        "log_errors_count": log_err,
        "mtp_timer_count": get_num(log_audit, ["mtp_timer_count"]),
        "bs_results": bs_results,
    }


# ---------------------------------------------------------------------------
# Short / long matrix
# ---------------------------------------------------------------------------
def build_matrix(stem, data):
    """Matrix JSON: top-level boot_wait_s, ruler, bs_results (keyed by BS), full_log_error_lines_count."""
    raw_bs = data.get("bs_results")
    http_err_total = 0
    if isinstance(raw_bs, dict) and raw_bs:
        http_err_total = sum((v or {}).get("http_errors_count") or 0
                             for v in raw_bs.values() if isinstance(v, dict))
    elif isinstance(raw_bs, list):
        http_err_total = sum((v or {}).get("http_errors_count") or 0
                             for v in raw_bs if isinstance(v, dict))
    full_log_err = get_num(data, ["full_log_error_lines_count"])
    if full_log_err is None:
        full_log_err = get_num(data, ["log_errors_count"])
    return {
        "boot_wait_s": get_num(data, ["boot_wait_s"]),
        "ruler_verdict": parse_ruler(data.get("ruler"))["verdict"],
        "ruler": parse_ruler(data.get("ruler")),
        "bs_results": norm_bs_results(raw_bs),
        "http_errors_count_total": http_err_total,
        "full_log_error_lines_count": full_log_err,
    }


def matrix_gate(entry):
    """Gate for short/long matrix cases. Returns the `gates` dict entry."""
    ruler = entry.get("ruler") or {}
    counts = ruler.get("zero_counts") or {}
    ruler_pass = ruler.get("verdict") == "PASS"
    ruler_c123_zero = bool(counts) and all(counts.values()) and ruler_pass
    bs = entry.get("bs_results") or {}
    pcts = [b.get("musa_graph_true_pct") for b in bs.values() if b.get("agg_tok_s")]
    graph_ok = bool(pcts) and all(p is not None and p >= GRAPH_PCT_TARGET - FLOAT_EPS
                                  for p in pcts)
    http_ok = (entry.get("http_errors_count_total") or 0) == 0
    log_ok = (entry.get("full_log_error_lines_count") or 0) == 0
    checks = {
        "ruler_pass": ruler_pass,
        "ruler_c1c2c3_zero": ruler_c123_zero,
        "graph_pct_100": graph_ok,
        "http_errors_zero": http_ok,
        "log_errors_zero": log_ok,
    }
    reasons = []
    failed_prompt_bs = [b for b, v in bs.items() if all_prompts_failed(v)]
    if not ruler_pass:
        reasons.append("ruler verdict=%s" % ruler.get("verdict"))
    if not ruler_c123_zero:
        reasons.append("ruler C1/C2/C3 not all zero: c1=%r c2=%r c3=%r"
                       % (ruler.get("c1_max_abs"), ruler.get("c2_max_abs"), ruler.get("c3_max_abs")))
    if not graph_ok:
        reasons.append("musa_graph_true_pct != 100 for measured BS (got %r)" % (pcts or None))
    if not http_ok:
        reasons.append("http_errors_count_total=%s" % entry.get("http_errors_count_total"))
    if not log_ok:
        reasons.append("full_log_error_lines_count=%s" % entry.get("full_log_error_lines_count"))
    if failed_prompt_bs:
        reasons.append("no successful prompts at BS=%s" % ",".join(sorted(failed_prompt_bs)))
    forced = FORCED_STATUS.get(entry.get("_case"))
    if forced:
        reasons.append("status forced to %s (server died / connection refused during matrix run)"
                       % forced)
    verdict = "PASS" if all(checks.values()) and not failed_prompt_bs and not forced else "FAIL"
    out = {"verdict": verdict, "reasons": reasons, "checks": checks}
    if forced:
        out["status"] = forced
    return out


def smoke_gate(entry):
    checks = {
        "ruler_pass": entry.get("ruler_verdict") == "PASS",
        "ruler_c1c2c3_zero": all((entry.get("ruler") or {}).get("zero_counts", {}).values()),
        "graph_pct_100": (entry.get("musa_graph_true_pct") or 0) >= GRAPH_PCT_TARGET - FLOAT_EPS,
        "http_errors_zero": (entry.get("http_errors_count") or 0) == 0,
        "log_errors_zero": (entry.get("log_errors_count") or 0) == 0,
    }
    reasons = ["%s failed" % k for k, v in checks.items() if not v]
    if entry.get("agg_tok_s") in (None, 0):
        checks["agg_tok_s_positive"] = False
        reasons.append("agg_tok_s missing or 0")
    return {"verdict": "PASS" if not reasons else "FAIL", "reasons": reasons, "checks": checks}


def missing_gate(reason="result JSON not generated yet"):
    return {
        "verdict": "MISSING",
        "reasons": [reason],
        "checks": {"ruler_pass": False, "ruler_c1c2c3_zero": False, "graph_pct_100": False,
                   "http_errors_zero": False, "log_errors_zero": False},
    }


# ---------------------------------------------------------------------------
# Case-name metadata (K = SPEC_STEPS, draft source)
# ---------------------------------------------------------------------------
def case_meta(stem):
    m = re.search(r"_k(\d+)(?:_m(\d+))?$", stem)
    k = int(m.group(1)) if m else None
    m_tree = int(m.group(2)) if m and m.group(2) else None
    if "native" in stem:
        src = "native"
    elif "prv2" in stem:
        src = "prv2"
    elif "ctrl" in stem:
        src = "ctrl"
    else:
        src = "unknown"
    dtype = None
    for cand in ("fp8", "bf16"):
        if re.search(r"_%s(_|$)" % cand, stem):
            dtype = cand
    ctx = re.search(r"_(32k|64k|128k)_", stem)
    return {
        "case": stem,
        "K_SPEC_STEPS": k,
        "draft_source": src,
        "draft_dtype": dtype,
        "ctx_tag": ctx.group(1) if ctx else None,
        "m_tree": m_tree,
    }


def pick_best(scope_name, scope_block, scope_kind):
    """Pick the case with the highest agg_tok_s inside the scope. MISSING scope -> MISSING."""
    cands = []
    for case, entry in scope_block.items():
        if entry is None:
            continue
        if scope_kind == "matrix":
            for bs, b in (entry.get("bs_results") or {}).items():
                if b.get("agg_tok_s"):
                    cands.append((b["agg_tok_s"], case, bs, b))
        else:
            if entry.get("agg_tok_s"):
                cands.append((entry["agg_tok_s"], case, entry.get("num_prompts"), entry))
    if not cands:
        return {"verdict": "MISSING", "case": None,
                "reason": "no case with a positive agg_tok_s in scope %s" % scope_name}
    cands.sort(key=lambda x: x[0], reverse=True)
    top_tok, case, bs, blk = cands[0]
    meta = case_meta(case)
    out = {
        "case": case,
        "scope": scope_name,
        "BS": bs,
        "K_SPEC_STEPS": meta["K_SPEC_STEPS"],
        "draft_source": meta["draft_source"],
        "draft_dtype": meta["draft_dtype"],
        "agg_tok_s": top_tok,
        "gamma": blk.get("gamma"),
        "musa_graph_true_pct": blk.get("musa_graph_true_pct"),
        "p50_e2e_s": blk.get("p50_e2e_s"),
        "verdict": "PASS",
    }
    if len(cands) > 1:
        out["runner_up"] = {"case": cands[1][1], "BS": cands[1][2], "agg_tok_s": cands[1][0]}
    return out


# ---------------------------------------------------------------------------
# Markdown tables
# ---------------------------------------------------------------------------
def fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        return ("%%.%df" % nd) % v
    return str(v)


def md_table(title, cases, scope_block, bs_list, status_of=None):
    lines = ["### " + title, "",
             "| case | K | draft | status | boot_wait_s | ruler | "
             + " | ".join("BS=%s tok/s" % b for b in bs_list)
             + " | " + " | ".join("BS=%s gamma" % b for b in bs_list)
             + " | " + " | ".join("BS=%s graph%%" % b for b in bs_list) + " |",
             "|" + "---|" * (5 + 3 * len(bs_list))]
    for case in cases:
        entry = scope_block.get(case)
        meta = case_meta(case)
        if entry is None:
            row = [case, fmt(meta["K_SPEC_STEPS"]), meta["draft_source"], "**MISSING**",
                   "-", "-"] + ["-"] * (3 * len(bs_list))
            lines.append("| " + " | ".join(row) + " |")
            continue
        bs = entry.get("bs_results") or {}
        tok = [fmt((bs.get(b) or {}).get("agg_tok_s")) if bs else "-" for b in bs_list]
        gam = [fmt((bs.get(b) or {}).get("gamma"), 3) if bs else "-" for b in bs_list]
        gp = [fmt((bs.get(b) or {}).get("musa_graph_true_pct"), 1) if bs else "-" for b in bs_list]
        status = status_of(case) if status_of else entry.get("_status") or "-"
        row = [case, fmt(meta["K_SPEC_STEPS"]), meta["draft_source"], status,
               fmt(entry.get("boot_wait_s")), fmt(entry.get("ruler_verdict"))]
        row += tok + gam + gp
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    now = datetime.now(timezone.utc)
    prior_note = None
    if SUMMARY_PATH.is_file():
        bak = SUMMARY_PATH.with_name(
            SUMMARY_PATH.name + ".bak_" + now.strftime("%Y%m%d_%H%M%S"))
        shutil.copy2(SUMMARY_PATH, bak)
        prior_note = "previous summary backed up to %s" % bak.name
        print("[backup] %s" % bak, file=sys.stderr)
    else:
        print("[backup] no existing summary; nothing to back up", file=sys.stderr)

    # -- smoke
    smoke_block, smoke_gates = {}, {}
    for stem in SMOKE_CASES:
        data = load_case(stem)
        if data is None:
            smoke_block[stem] = None
            smoke_gates[stem] = missing_gate()
            continue
        e, err = safe_build(build_smoke, stem, data)
        if err:
            smoke_block[stem] = None
            smoke_gates[stem] = missing_gate("parse error: " + err)
            continue
        e["_case"] = stem
        smoke_block[stem] = e
        smoke_gates[stem] = smoke_gate(e)

    # -- short / long
    def build_scope(cases):
        block, gates = {}, {}
        for stem in cases:
            data = load_case(stem)
            if data is None:
                block[stem] = None
                gates[stem] = missing_gate()
                continue
            e, err = safe_build(build_matrix, stem, data)
            if err:
                block[stem] = None
                gates[stem] = missing_gate("parse error: " + err)
                continue
            e["_case"] = stem
            g = matrix_gate(e)
            e["_status"] = g.get("status", g["verdict"])
            block[stem] = e
            gates[stem] = g
        return block, gates

    def gate_status(gates, case):
        return gates[case].get("status") or gates[case]["verdict"]

    short_block, short_gates = build_scope(SHORT_CASES)
    long_block, long_gates = build_scope(LONG_CASES)

    # -- summary table
    table = []
    for case, e in smoke_block.items():
        if e is None:
            table.append({"case": case, "scope": "smoke", "bs": None, "agg_tok_s": None,
                          "gamma": None, "graph_pct": None, "verdict": "MISSING"})
            continue
        table.append({"case": case, "scope": "smoke", "bs": e.get("num_prompts"),
                      "agg_tok_s": e.get("agg_tok_s"), "gamma": e.get("gamma"),
                      "graph_pct": e.get("musa_graph_true_pct"),
                      "verdict": smoke_gates[case]["verdict"]})
    for scope, block, gates in (("short", short_block, short_gates), ("long", long_block, long_gates)):
        for case, e in block.items():
            if e is None:
                for bs in ("1", "4", "8"):
                    table.append({"case": case, "scope": scope, "bs": int(bs), "agg_tok_s": None,
                                  "gamma": None, "graph_pct": None, "verdict": "MISSING"})
                continue
            for bs, b in e["bs_results"].items():
                table.append({"case": case, "scope": scope,
                              "bs": int(bs) if str(bs).isdigit() else bs,
                              "agg_tok_s": b.get("agg_tok_s"), "gamma": b.get("gamma"),
                              "graph_pct": b.get("musa_graph_true_pct"),
                              "verdict": gates[case].get("status", gates[case]["verdict"])})

    # -- best config
    long_all_present = all(long_block.get(c) is not None for c in LONG_CASES)
    long_all_pass = long_all_present and all(long_gates[c]["verdict"] == "PASS" for c in LONG_CASES)
    best = {
        "short_64k": pick_best("p4_mat", {k: v for k, v in short_block.items() if "64k" in k}, "matrix"),
        "long_1k_4k": pick_best("p4_long", long_block, "matrix"),
    }

    # -- notes
    notes = []
    if prior_note:
        notes.append(prior_note)
    notes.append("Inputs are read-only: only results/p4_*.json files are read; "
                 "no raw result JSON is rewritten by this script.")
    notes.append("Smoke JSON in this snapshot carries decode + log_audit (not bs_results); "
                 "tok/gamma read from decode.agg_tok_s/decode.gamma, graph%% and log errors "
                 "from log_audit.")
    notes.append("p4_mat_ctrl_32k_k5_m16: ruler PASS, but every BS returned "
                 "num_prompts_ok=0 with http_errors_count == num_prompts_sent "
                 "(TimeoutError then Connection refused) => server died mid-run; "
                 "status forced to watchdog_timeout and gate FAIL.")
    if any(short_block.get(c) is None for c in OPTIONAL_SHORT):
        notes.append("Optional 32K cross-check files not yet generated: "
                     + ", ".join(c for c in OPTIONAL_SHORT if short_block.get(c) is None))
    missing_long = [c for c in LONG_CASES if long_block.get(c) is None]
    if missing_long:
        notes.append("Long-context matrix not yet generated (MISSING, no numbers fabricated): "
                     + ", ".join(missing_long))
    else:
        bad_long = [c for c in LONG_CASES if long_gates[c]["verdict"] != "PASS"]
        if bad_long:
            notes.append("Long-context cases failing gates: " + ", ".join(bad_long))
    notes.append("best_config.tie_break: highest agg_tok_s within the scope "
                 "(short_64k = p4_mat_*_64k_*, long_1k_4k = p4_long_*); a single case may "
                 "supply identical numbers at several BS, the BS with the highest tok/s wins.")
    notes.append("Context split: short matrix = 64K val, lp=64 short prompts; "
                 "long matrix = 32K val block, prompt 1k-4k generation (per matrix run config).")
    old = []
    if SUMMARY_PATH.is_file():
        try:
            with SUMMARY_PATH.open("r", encoding="utf-8") as f:
                old = json.load(f).get("remaining_when_resumed") or []
        except (ValueError, OSError):
            old = []
    for item in old:
        notes.append("carried over from previous summary (remaining_when_resumed): " + str(item))

    status = "completed" if (long_all_present and long_all_pass and len(LONG_CASES) == 4) else "partial"

    summary = {
        "status": status,
        "generated_at": now.isoformat().replace("+00:00", "Z"),
        "hardware_state": dict(HARDWARE_STATE),
        "smoke_8x128_tp1": {k: v for k, v in smoke_block.items()},
        "short_context_matrix_tp1_val64_short": short_block,
        "long_context_matrix_tp1_val32_long_1k_4k": long_block,
        "gates": {**smoke_gates, **short_gates, **long_gates},
        "summary_table": table,
        "best_config": best,
        "notes": notes,
    }
    # strip private markers before serialisation
    for blk in (summary["smoke_8x128_tp1"], summary["short_context_matrix_tp1_val64_short"],
                summary["long_context_matrix_tp1_val32_long_1k_4k"]):
        for v in blk.values():
            if isinstance(v, dict):
                v.pop("_case", None)
                v.pop("_status", None)
    tmp = SUMMARY_PATH.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp.replace(SUMMARY_PATH)

    # -- human readable stdout
    print()
    print("status = %s   generated_at = %s" % (status, summary["generated_at"]))
    print("summary -> %s" % SUMMARY_PATH)
    print()
    print("## Phase 4 short-context matrix (64K val, short prompts)")
    print()
    for line in md_table("Short-context matrix (BS=1/4/8) [tok/s]", SHORT_CASES, short_block, ["1", "4", "8"],
                      lambda c: gate_status(short_gates, c)):
        print(line)
    print("## Phase 4 long-context matrix (32K val, 1k-4k generation)")
    print()
    for line in md_table("Long-context matrix (BS=1/4) [tok/s]", LONG_CASES, long_block, ["1", "4"],
                      lambda c: gate_status(long_gates, c)):
        print(line)
    print("## Gate verdicts")
    print()
    print("| case | verdict | reasons |")
    print("|---|---|---|")
    for case, g in summary["gates"].items():
        print("| %s | %s | %s |" % (case, g["verdict"], "; ".join(g["reasons"]) or "-"))
    print()
    print("best_config.short_64k = %s" % json.dumps(best["short_64k"], ensure_ascii=False))
    print("best_config.long_1k_4k = %s" % json.dumps(best["long_1k_4k"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
