#!/usr/bin/env python3
"""Compact Phase 0 smoke evaluator: health wait, ruler.py, 8-prompt sequential decode, and server log audit."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional


def _get(url: str, timeout: int = 5) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def _post(url: str, payload: Dict[str, Any], timeout: int = 300) -> Dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_for_health(port: int, server_log: str, timeout_s: int = 300) -> float:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while True:
        elapsed = time.perf_counter() - t0
        try:
            _get(url, timeout=3)
            return elapsed
        except Exception:
            if server_log and os.path.exists(server_log) and elapsed > 5.0:
                with open(server_log, "r", errors="replace") as f:
                    tail_lines = f.readlines()[-40:]
                tail = "".join(tail_lines)
                if "kill_process_tree called" in tail or "Received sigquit" in tail or "Capture cuda graph failed" in tail:
                    raise RuntimeError(f"Server on port {port} crashed during startup after {elapsed:.1f}s.\nLog tail:\n{tail}")
            if elapsed > timeout_s:
                tail = ""
                if server_log and os.path.exists(server_log):
                    with open(server_log, "r", errors="replace") as f:
                        tail = "".join(f.readlines()[-60:])
                raise TimeoutError(f"Server on port {port} failed health check after {timeout_s}s.\nLog tail:\n{tail}")
            time.sleep(2.0)


def run_ruler(port: int) -> Dict[str, Any]:
    cmd = [
        sys.executable,
        "/h/ruler.py",
        "--ids",
        "/h/data/ids_src.json",
        "--len",
        "51",
        "60",
        "--port",
        str(port),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    out = proc.stdout + "\n" + proc.stderr
    c1 = re.search(r'"C1"\s*:\s*([0-9.eE+-]+)', out) or re.search(r"C1[^\n]*?max\|diff\|=([0-9.eE+-]+)", out)
    c2 = re.search(r'"C2"\s*:\s*([0-9.eE+-]+)', out) or re.search(r"C2[^\n]*?max\|diff\|=([0-9.eE+-]+)", out)
    c3_vals = [float(x) for x in re.findall(r'"C3_[^"]*"\s*:\s*([0-9.eE+-]+)', out)]
    c3 = max(c3_vals) if c3_vals else None
    verdict = re.search(r"VERDICT:\s*([A-Z]+)", out)
    passed = proc.returncode == 0 and ("VERDICT: PASS" in out)
    return {
        "returncode": proc.returncode,
        "passed": passed,
        "verdict": verdict.group(1) if verdict else ("PASS" if passed else "FAIL"),
        "c1_max_abs": float(c1.group(1)) if c1 else None,
        "c2_max_abs": float(c2.group(1)) if c2 else None,
        "c3_max_abs": c3,
        "raw_output": out.strip(),
    }


def load_prompts(path: str, limit: int) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    prompts: List[Dict[str, Any]] = []
    for item in data[:limit]:
        if isinstance(item, str):
            prompts.append({"text": item})
        elif isinstance(item, dict):
            if "input_ids" in item:
                prompts.append({"input_ids": item["input_ids"]})
            else:
                txt = item.get("prompt") or item.get("text") or item.get("input") or ""
                prompts.append({"text": txt})
    return prompts


def parse_server_log(server_log: str, decode_start_line: int = 0) -> Dict[str, Any]:
    if not server_log or not os.path.exists(server_log):
        return {}
    with open(server_log, "r", errors="replace") as f:
        lines = f.readlines()

    # Track boot info across entire log, and decode/errors after decode_start_line
    weight_mem_lines: List[str] = []
    kv_mem_lines: List[str] = []
    graph_capture_lines: List[str] = []
    worker_info_lines: List[str] = []

    for l in lines:
        ls = l.strip()
        if "Load weight end" in ls or "model weight" in ls.lower():
            weight_mem_lines.append(ls)
        if "KV Cache is allocated" in ls or "Mamba Cache" in ls or "token slot" in ls.lower() or "max_total_num_tokens" in ls:
            kv_mem_lines.append(ls)
        if "Capture cuda graph" in ls or "Capturing" in ls or "cuda graph" in ls.lower():
            if len(graph_capture_lines) < 25:
                graph_capture_lines.append(ls)
        if "EAGLEWorker" in ls or "Speculative" in ls or "speculative" in ls or "Qwen3_5" in ls:
            if len(worker_info_lines) < 30:
                worker_info_lines.append(ls)

    active_lines = lines[decode_start_line:]
    # Decode batch lines: grep (musa|cuda)_graph: (True|False) and accept len:
    graph_true = 0
    graph_false = 0
    accept_lens: List[float] = []
    for l in active_lines:
        if "Decode batch" in l:
            if re.search(r"(?:musa|cuda)[\s_]+graph\s*[:=]\s*True", l):
                graph_true += 1
            elif re.search(r"(?:musa|cuda)[\s_]+graph\s*[:=]\s*False", l):
                graph_false += 1
            m_acc = re.search(r"accept[\s_]+len(?:gth)?\s*[:=]\s*([0-9.]+)", l)
            if m_acc:
                accept_lens.append(float(m_acc.group(1)))

    # [QFNMX_MTP_TIME] parsing: "[QFNMX_MTP_TIME] step=1 bs=1 draft=...ms verify=...ms extend=...ms tot=...ms"
    mtp_draft_ms: List[float] = []
    mtp_verify_ms: List[float] = []
    mtp_extend_ms: List[float] = []
    mtp_total_ms: List[float] = []
    mtp_samples: List[str] = []

    for l in active_lines:
        if "[QFNMX_MTP_TIME]" in l or "[MTP_TIMER]" in l:
            ls = l.strip()
            if len(mtp_samples) < 5:
                mtp_samples.append(ls)
            for pat, bucket in (
                (r"\bdraft\s*[=:]\s*([0-9.]+)\s*(ms|us)?", mtp_draft_ms),
                (r"\bverify\s*[=:]\s*([0-9.]+)\s*(ms|us)?", mtp_verify_ms),
                (r"\bextend\s*[=:]\s*([0-9.]+)\s*(ms|us)?", mtp_extend_ms),
                (r"\b(?:tot|total)\s*[=:]\s*([0-9.]+)\s*(ms|us)?", mtp_total_ms),
            ):
                m = re.search(pat, ls, re.IGNORECASE)
                if m:
                    val = float(m.group(1))
                    unit = (m.group(2) or "ms").lower()
                    if unit == "us":
                        val /= 1000.0
                    bucket.append(val)

    err_patterns = ("Traceback", "RuntimeError", "ERROR", "FATAL", "MUSA error", "AssertionError")
    error_lines = [l.strip() for l in lines if any(p in l for p in err_patterns) and "error_lines" not in l]

    total_graph = graph_true + graph_false
    graph_pct = (100.0 * graph_true / total_graph) if total_graph > 0 else None

    def _avg(xs: List[float]) -> Optional[float]:
        return round(sum(xs) / len(xs), 4) if xs else None

    return {
        "total_log_lines": len(lines),
        "graph_true": graph_true,
        "graph_false": graph_false,
        "musa_graph_true_pct": round(graph_pct, 2) if graph_pct is not None else None,
        "log_accept_len_avg": _avg(accept_lens),
        "mtp_timer_count": max(len(mtp_draft_ms), len(mtp_verify_ms), len(mtp_extend_ms)),
        "mtp_timer_draft_ms_avg": _avg(mtp_draft_ms),
        "mtp_timer_verify_ms_avg": _avg(mtp_verify_ms),
        "mtp_timer_extend_ms_avg": _avg(mtp_extend_ms),
        "mtp_timer_total_ms_avg": _avg(mtp_total_ms),
        "mtp_timer_samples": mtp_samples,
        "error_lines_count": len(error_lines),
        "error_lines_head": error_lines[:10],
        "weight_mem_lines": weight_mem_lines[:5],
        "kv_mem_lines": kv_mem_lines[:10],
        "graph_capture_lines": graph_capture_lines[:10],
        "worker_info_lines": worker_info_lines[:15],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=31004)
    parser.add_argument("--prompts", type=str, default="/h/looped_mtp/prompts_val64_short.json")
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--server-log", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--health-timeout", type=int, default=300)
    args = parser.parse_args()

    boot_wait_s = wait_for_health(args.port, args.server_log, timeout_s=args.health_timeout)
    print(f"[smoke_eval] Server ready in {boot_wait_s:.1f}s")

    ruler_res = run_ruler(args.port)
    print(f"[smoke_eval] ruler.py -> verdict={ruler_res['verdict']} C1={ruler_res['c1_max_abs']} C2={ruler_res['c2_max_abs']} C3={ruler_res['c3_max_abs']}")
    if not ruler_res["passed"]:
        print(ruler_res["raw_output"])

    prompts = load_prompts(args.prompts, args.num_prompts)
    url = f"http://127.0.0.1:{args.port}/generate"

    # Warmup 1 short call before marking decode_start_line
    _warm_req = dict(prompts[0])
    _warm_req["sampling_params"] = {"max_new_tokens": 16, "temperature": 0.0}
    _ = _post(url, _warm_req)

    # Mark log line offset right before running the measured decode prompts
    decode_start_line = 0
    if os.path.exists(args.server_log):
        with open(args.server_log, "r", errors="replace") as f:
            decode_start_line = len(f.readlines())

    total_comp_tokens = 0
    total_verify_ct = 0
    per_prompt: List[Dict[str, Any]] = []
    t_all0 = time.perf_counter()
    for idx, p in enumerate(prompts):
        t0 = time.perf_counter()
        req_body = dict(p)
        req_body["sampling_params"] = {"max_new_tokens": args.max_new_tokens, "temperature": 0.0}
        resp = _post(url, req_body)
        dt = time.perf_counter() - t0
        meta = resp.get("meta_info", {})
        comp_toks = int(meta.get("completion_tokens", len(resp.get("output_ids", []))))
        verify_ct = meta.get("spec_verify_ct")
        total_comp_tokens += comp_toks
        if verify_ct is not None:
            total_verify_ct += int(verify_ct)
        sample_txt = (resp.get("text") or "")[:120].replace("\n", "\\n")
        per_prompt.append(
            {
                "idx": idx,
                "prompt_tokens": meta.get("prompt_tokens"),
                "completion_tokens": comp_toks,
                "spec_verify_ct": verify_ct,
                "e2e_s": round(dt, 4),
                "tok_s": round(comp_toks / dt, 2) if dt > 0 else 0.0,
                "sample_head": sample_txt,
            }
        )
    wall_s = time.perf_counter() - t_all0
    gamma = (total_comp_tokens / total_verify_ct) if total_verify_ct > 0 else None

    log_audit = parse_server_log(args.server_log, decode_start_line=decode_start_line)
    summary = {
        "boot_wait_s": round(boot_wait_s, 2),
        "ruler": ruler_res,
        "decode": {
            "num_prompts": len(prompts),
            "max_new_tokens": args.max_new_tokens,
            "total_completion_tokens": total_comp_tokens,
            "total_verify_ct": total_verify_ct if total_verify_ct > 0 else None,
            "gamma": round(gamma, 4) if gamma is not None else None,
            "wall_s": round(wall_s, 3),
            "agg_tok_s": round(total_comp_tokens / wall_s, 2) if wall_s > 0 else 0.0,
            "samples": per_prompt[:3],
        },
        "log_audit": log_audit,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(
        f"[smoke_eval] decode tok/s={summary['decode']['agg_tok_s']} "
        f"gamma={summary['decode']['gamma']} "
        f"graph_pct={log_audit.get('musa_graph_true_pct')} "
        f"err={log_audit.get('error_lines_count')}"
    )
    if log_audit.get("mtp_timer_count", 0) > 0:
        print(
            f"[smoke_eval] MTP_TIMER draft={log_audit.get('mtp_timer_draft_ms_avg')}ms "
            f"verify={log_audit.get('mtp_timer_verify_ms_avg')}ms "
            f"extend={log_audit.get('mtp_timer_extend_ms_avg')}ms "
            f"total={log_audit.get('mtp_timer_total_ms_avg')}ms"
        )
    if not ruler_res["passed"] or log_audit.get("error_lines_count", 0) > 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
