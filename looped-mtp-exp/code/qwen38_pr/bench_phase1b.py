#!/usr/bin/env python3
"""Concurrent Phase 1B benchmark harness: health wait, ruler.py, BS=1/4/8/16 sweep, and per-BS log audit."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional


def _get(url: str, timeout: int = 5) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def _post(url: str, payload: Dict[str, Any], timeout: int = 360) -> Dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_for_health(port: int, server_log: str, timeout_s: int = 360) -> float:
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
                    tail = "".join(f.readlines()[-40:])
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
    c1 = re.search(r'"C1"\s*:\s*([0-9.eE+-]+)', out)
    c2 = re.search(r'"C2"\s*:\s*([0-9.eE+-]+)', out)
    c3_vals = [float(x) for x in re.findall(r'"C3_[^"]*"\s*:\s*([0-9.eE+-]+)', out)]
    c3 = max(c3_vals) if c3_vals else None
    passed = proc.returncode == 0 and ("VERDICT: PASS" in out)
    return {
        "returncode": proc.returncode,
        "passed": passed,
        "verdict": "PASS" if passed else "FAIL",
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


def _line_count(path: str) -> int:
    if not path or not os.path.exists(path):
        return 0
    with open(path, "r", errors="replace") as f:
        return len(f.readlines())


def _audit_log_slice(path: str, start_line: int, end_line: Optional[int] = None) -> Dict[str, Any]:
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", errors="replace") as f:
        lines = f.readlines()
    sliced = lines[start_line:end_line] if end_line is not None else lines[start_line:]
    graph_true = 0
    graph_false = 0
    for l in sliced:
        if "Decode batch" in l:
            if re.search(r"(?:musa|cuda)[\s_]+graph\s*[:=]\s*True", l):
                graph_true += 1
            elif re.search(r"(?:musa|cuda)[\s_]+graph\s*[:=]\s*False", l):
                graph_false += 1
    err_patterns = ("Traceback", "RuntimeError", "ERROR", "FATAL", "MUSA error", "AssertionError")
    err_lines = [l.strip() for l in sliced if any(p in l for p in err_patterns)]
    tot_g = graph_true + graph_false
    pct = round(100.0 * graph_true / tot_g, 2) if tot_g > 0 else None
    return {
        "graph_true": graph_true,
        "graph_false": graph_false,
        "musa_graph_true_pct": pct,
        "error_lines_count": len(err_lines),
        "error_lines_head": err_lines[:10],
    }


def run_bs_wave(url: str, prompts: List[Dict[str, Any]], bs: int, max_new_tokens: int) -> Dict[str, Any]:
    def _one(idx_p):
        idx, p = idx_p
        body = dict(p)
        body["sampling_params"] = {"max_new_tokens": max_new_tokens, "temperature": 0.0}
        t0 = time.perf_counter()
        resp = _post(url, body, timeout=360)
        dt = time.perf_counter() - t0
        meta = resp.get("meta_info", {})
        comp = int(meta.get("completion_tokens", len(resp.get("output_ids", []))))
        vct = meta.get("spec_verify_ct")
        return {
            "idx": idx,
            "comp_tokens": comp,
            "verify_ct": int(vct) if vct is not None else 0,
            "has_verify_ct": vct is not None,
            "e2e_s": dt,
            "tok_s": comp / dt if dt > 0 else 0.0,
        }

    results: List[Dict[str, Any]] = []
    http_errors: List[str] = []
    t_wall0 = time.perf_counter()
    if bs == 1:
        for item in enumerate(prompts):
            try:
                results.append(_one(item))
            except Exception as e:
                http_errors.append(f"idx={item[0]}: {type(e).__name__}: {e}")
    else:
        with ThreadPoolExecutor(max_workers=bs) as pool:
            futs = [pool.submit(_one, item) for item in enumerate(prompts)]
            for fut in as_completed(futs):
                try:
                    results.append(fut.result())
                except Exception as e:
                    http_errors.append(f"{type(e).__name__}: {e}")
    wall_s = time.perf_counter() - t_wall0

    tot_comp = sum(r["comp_tokens"] for r in results)
    tot_vct = sum(r["verify_ct"] for r in results)
    any_vct = any(r["has_verify_ct"] for r in results)
    e2es = sorted(r["e2e_s"] for r in results)
    req_tps = [r["tok_s"] for r in results]
    p50_e2e = e2es[len(e2es) // 2] if e2es else None

    return {
        "bs": bs,
        "num_prompts_sent": len(prompts),
        "num_prompts_ok": len(results),
        "http_errors_count": len(http_errors),
        "http_errors_head": http_errors[:5],
        "total_completion_tokens": tot_comp,
        "total_verify_ct": tot_vct if any_vct else None,
        "gamma": round(tot_comp / tot_vct, 4) if (any_vct and tot_vct > 0) else None,
        "wall_s": round(wall_s, 3),
        "agg_tok_s": round(tot_comp / wall_s, 2) if wall_s > 0 else 0.0,
        "per_req_tok_s_mean": round(sum(req_tps) / len(req_tps), 2) if req_tps else 0.0,
        "p50_e2e_s": round(p50_e2e, 3) if p50_e2e is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=31004)
    parser.add_argument("--prompts", type=str, default="/h/looped_mtp/prompts_val64_short.json")
    parser.add_argument("--bs-list", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--prompts-bs1", type=int, default=16)
    parser.add_argument("--prompts-multi", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--server-log", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--health-timeout", type=int, default=360)
    args = parser.parse_args()

    boot_wait_s = wait_for_health(args.port, args.server_log, timeout_s=args.health_timeout)
    print(f"[bench_phase1b] Server ready in {boot_wait_s:.1f}s")

    ruler_res = run_ruler(args.port)
    print(f"[bench_phase1b] ruler.py -> verdict={ruler_res['verdict']} C1={ruler_res['c1_max_abs']} C2={ruler_res['c2_max_abs']} C3={ruler_res['c3_max_abs']}")
    if not ruler_res["passed"]:
        print(ruler_res["raw_output"])

    all_prompts = load_prompts(args.prompts, max(args.prompts_bs1, args.prompts_multi))
    url = f"http://127.0.0.1:{args.port}/generate"

    # 1 short warmup before BS sweep
    _warm = dict(all_prompts[0])
    _warm["sampling_params"] = {"max_new_tokens": 16, "temperature": 0.0}
    _ = _post(url, _warm)

    bs_results: Dict[str, Any] = {}
    any_http_err = False
    any_log_err = False

    for bs in args.bs_list:
        n_p = args.prompts_bs1 if bs == 1 else args.prompts_multi
        subset = all_prompts[:n_p]
        l0 = _line_count(args.server_log)
        res = run_bs_wave(url, subset, bs=bs, max_new_tokens=args.max_new_tokens)
        l1 = _line_count(args.server_log)
        audit = _audit_log_slice(args.server_log, l0, l1)
        res.update(audit)
        bs_results[str(bs)] = res
        if res.get("http_errors_count", 0) > 0:
            any_http_err = True
        if res.get("error_lines_count", 0) > 0:
            any_log_err = True
        print(
            f"[bench_phase1b] BS={bs:2d} n={n_p:2d} | agg={res['agg_tok_s']:6.2f} tok/s "
            f"req_mean={res['per_req_tok_s_mean']:5.2f} p50={res['p50_e2e_s']}s "
            f"gamma={res['gamma']} graph={res.get('musa_graph_true_pct')}% "
            f"http_err={res['http_errors_count']} log_err={res.get('error_lines_count')}"
        )

    full_audit = _audit_log_slice(args.server_log, 0, None)
    summary = {
        "boot_wait_s": round(boot_wait_s, 2),
        "ruler": ruler_res,
        "bs_results": bs_results,
        "full_log_error_lines_count": full_audit.get("error_lines_count", 0),
        "full_log_error_lines_head": full_audit.get("error_lines_head", []),
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if not ruler_res["passed"] or any_http_err or any_log_err or full_audit.get("error_lines_count", 0) > 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
