#!/usr/bin/env python3
"""Comprehensive benchmark & MTP verification suite for Qwen4-35B-A3B-NVFP4 on GPU 4."""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "http://127.0.0.1:31040"


def post_json(path: str, payload: dict, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_text(path: str, timeout: float = 10.0) -> str:
    try:
        with urllib.request.urlopen(f"{BASE}{path}", timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def parse_spec_metrics(metrics_text: str) -> dict:
    out = {}
    for line in metrics_text.splitlines():
        if line.startswith("#"):
            continue
        if "spec_" in line or "accept" in line:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    out[parts[0]] = float(parts[-1])
                except ValueError:
                    pass
    return out


def stream_chat(messages: list[dict], max_tokens: int, extra: dict | None = None, timeout: float = 240.0) -> dict:
    payload = {
        "model": "Qwen4-35B-A3B-NVFP4",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra:
        payload.update(extra)
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    content = []
    reasoning = []
    usage = None
    finish_reason = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("reasoning_content"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    reasoning.append(delta["reasoning_content"])
                if delta.get("content"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    content.append(delta["content"])
                if choices[0].get("finish_reason"):
                    finish_reason = choices[0]["finish_reason"]
    total = time.perf_counter() - t0
    return {
        "ttft": ttft or total,
        "total": total,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "usage": usage or {},
        "finish_reason": finish_reason,
    }


def gen_text_req(text: str, max_tokens: int, ignore_eos: bool = True, timeout: float = 300.0) -> dict:
    payload = {
        "text": text,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": max_tokens,
            "min_new_tokens": max_tokens if ignore_eos else 1,
            "ignore_eos": ignore_eos,
        },
    }
    t0 = time.perf_counter()
    res = post_json("/generate", payload, timeout=timeout)
    dt = time.perf_counter() - t0
    mi = res.get("meta_info", {})
    return {
        "wall": dt,
        "prompt_tokens": int(mi.get("prompt_tokens", 0)),
        "completion_tokens": int(mi.get("completion_tokens", 0)),
        "spec_verify_ct": int(mi.get("spec_verify_ct", 0) or 0),
        "text": res.get("text", ""),
        "output_ids": res.get("output_ids", []),
        "e2e_latency": float(mi.get("e2e_latency", dt)),
    }


def make_salted_prompt(salt: int, target_tokens: int) -> str:
    words = [f"tok{salt}_{i%97}" for i in range(max(16, int(target_tokens * 0.48)))]
    return "Reference log sequence: " + " ".join(words) + "\nSummarize the last entry briefly."


def run_bs_sweep(bs_list: list[int], prompt_toks: int = 512, gen_toks: int = 256) -> None:
    print(f"\n=== DECODE SWEEP (prompt~{prompt_toks}, gen={gen_toks}) ===", flush=True)
    # Warmup
    _ = gen_text_req("Warmup prompt: summarize briefly.", max_tokens=16, ignore_eos=True)

    for bs in bs_list:
        if bs == 1:
            reps = []
            for rep in range(3):
                res = stream_chat(
                    [{"role": "user", "content": make_salted_prompt(10000 + rep, prompt_toks)}],
                    max_tokens=gen_toks,
                    extra={
                        "min_tokens": gen_toks,
                        "ignore_eos": True,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                u = res["usage"]
                ct = int(u.get("completion_tokens", 0))
                pt = int(u.get("prompt_tokens", 0))
                dec_t = max(res["total"] - res["ttft"], 1e-6)
                dec_tps = max(ct - 1, 1) / dec_t
                tpot_ms = dec_t * 1e3 / max(ct - 1, 1)
                reps.append((pt, ct, res["ttft"] * 1e3, dec_tps, tpot_ms))
                print(
                    f"  [bs=1 rep={rep}] prompt={pt} gen={ct} TTFT={res['ttft']*1e3:.1f}ms "
                    f"decode={dec_tps:.2f} tok/s (TPOT={tpot_ms:.2f} ms/tok)",
                    flush=True,
                )
            avg_tps = sum(r[3] for r in reps) / len(reps)
            avg_ms = sum(r[4] for r in reps) / len(reps)
            print(f"  => [bs=1 AVG] decode={avg_tps:.2f} tok/s (TPOT={avg_ms:.2f} ms/tok)", flush=True)
        else:
            prompts = [make_salted_prompt(20000 + bs * 100 + i, prompt_toks) for i in range(bs)]
            # Also capture TTFT proxy? Batch /generate aggregate wall measures full request end-to-end;
            # compute both wall agg_tps and pure-gen throughput after single-pass prefill if helpful,
            # matching Dec 4 bench_qwen4_s5000.py apple-to-apple formula (tot_gen / wall).
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=bs) as ex:
                outs = list(ex.map(lambda p: gen_text_req(p, gen_toks, ignore_eos=True, timeout=360.0), prompts))
            wall = time.perf_counter() - t0
            tot_gen = sum(o["completion_tokens"] for o in outs)
            tot_pt = sum(o["prompt_tokens"] for o in outs)
            verify_cts = [o["spec_verify_ct"] for o in outs if o["spec_verify_ct"] > 0]
            agg_tps = tot_gen / wall
            per_req_tps = agg_tps / bs
            spec_str = ""
            if verify_cts:
                avg_acc = tot_gen / sum(verify_cts)
                spec_str = f" spec_accept_len={avg_acc:.2f}"
            print(
                f"  [bs={bs} N={gen_toks}] total_prompt={tot_pt} total_gen={tot_gen} wall={wall:.3f}s "
                f"agg_decode={agg_tps:.2f} tok/s (per_req={per_req_tps:.2f} tok/s){spec_str}",
                flush=True,
            )


def run_prefill_sweep(lengths: list[int]) -> None:
    print("\n=== COLD PREFILL SWEEP (max_tokens=1, 3 salted repeats) ===", flush=True)
    for target_t in lengths:
        times = []
        pts = []
        for rep in range(3):
            txt = make_salted_prompt(50000 + target_t * 10 + rep, target_t)
            out = gen_text_req(txt, 1, ignore_eos=True, timeout=180.0)
            times.append(out["wall"])
            pts.append(out["prompt_tokens"])
        avg_t = sum(times) / len(times)
        avg_pt = sum(pts) / len(pts)
        print(
            f"  [Prefill target={target_t}] avg_prompt={avg_pt:.0f} tok avg_wall={avg_t:.3f}s "
            f"prefill={avg_pt/avg_t:.1f} tok/s (runs={[round(x,3) for x in times]})",
            flush=True,
        )


def run_mtp_checks() -> None:
    print("\n=== MTP DETERMINISM & BS=1 <-> BS=32 SWITCHBACK ===", flush=True)
    p_det = "Explain cleanly why NVFP4 group scaling reduces quantization error compared to per-tensor scaling."
    d1 = gen_text_req(p_det, 128, ignore_eos=False)
    d2 = gen_text_req(p_det, 128, ignore_eos=False)
    same = (d1["text"] == d2["text"]) and (d1["output_ids"] == d2["output_ids"])
    acc0 = (d1["completion_tokens"] / d1["spec_verify_ct"]) if d1["spec_verify_ct"] > 0 else 0.0
    print(f"  [Determinism temp=0] exact_match={same} len=({d1['completion_tokens']},{d2['completion_tokens']}) accept_len={acc0:.2f}", flush=True)
    assert same, "Non-deterministic output at temperature=0!"

    def single_phase(tag: str, salt: int):
        res = stream_chat(
            [{"role": "user", "content": make_salted_prompt(salt, 512)}],
            max_tokens=256,
            extra={
                "min_tokens": 256,
                "ignore_eos": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        ct = int(res["usage"].get("completion_tokens", 0))
        dec_t = max(res["total"] - res["ttft"], 1e-6)
        dec_tps = max(ct - 1, 1) / dec_t
        print(f"  [{tag}] decode={dec_tps:.2f} tok/s (TTFT={res['ttft']*1e3:.1f}ms)", flush=True)
        return dec_tps

    g1 = single_phase("Switchback pre-bs1", 70001)
    prompts32 = [make_salted_prompt(71000 + i, 512) for i in range(32)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=32) as ex:
        outs32 = list(ex.map(lambda p: gen_text_req(p, 128, ignore_eos=True, timeout=300.0), prompts32))
    wall32 = time.perf_counter() - t0
    tot32 = sum(o["completion_tokens"] for o in outs32)
    print(f"  [Switchback mid-bs32] total_gen={tot32} wall={wall32:.3f}s agg_decode={tot32/wall32:.2f} tok/s", flush=True)
    g2 = single_phase("Switchback post-bs1", 70002)

    # Measure direct spec_accept_length on /generate for bs=1
    m = gen_text_req(make_salted_prompt(70003, 512), 256, ignore_eos=True)
    acc_bs1 = (m["completion_tokens"] / m["spec_verify_ct"]) if m["spec_verify_ct"] > 0 else 0.0
    print(f"  [Switchback bs1 /generate] gen={m['completion_tokens']} verify_ct={m['spec_verify_ct']} accept_len={acc_bs1:.2f} (pre={g1:.2f}, post={g2:.2f} tok/s)", flush=True)
    if m["spec_verify_ct"] > 0:
        assert acc_bs1 >= 1.5, f"Low accept_len at bs=1: {acc_bs1:.2f}"


def run_multichunk_needle(target_tokens: int = 12000) -> None:
    print(f"\n=== MULTI-CHUNK NEEDLE TEST (~{target_tokens} tok, >8192 chunked prefill) ===", flush=True)
    filler_unit = (
        "The autonomous telemetry node recorded nominal pressure, nominal voltage, "
        "and nominal thermal headroom across all regional optical interconnects. "
    )
    # ~25 tokens per unit -> target ~12K tokens across >1 chunk of 8192
    n_half = max(120, int(target_tokens // 50))
    pre = filler_unit * n_half
    post = filler_unit * n_half
    needle = "MULTICHUNK_CALIBRATION_KEY_SIGMA7381"
    prompt = (
        f"{pre}\nRemember this exact calibration key: {needle}.\n{post}\n"
        "What is the exact calibration key mentioned above? Reply with the key only."
    )
    t0 = time.perf_counter()
    res = stream_chat(
        [{"role": "user", "content": prompt}],
        max_tokens=64,
        extra={"seed": 42, "chat_template_kwargs": {"enable_thinking": False}},
        timeout=180.0,
    )
    dt = time.perf_counter() - t0
    pt = int(res["usage"].get("prompt_tokens", 0))
    print(
        f"  [Needle ~{target_tokens}] prompt_tokens={pt} ttft={res['ttft']*1e3:.1f}ms total={dt:.2f}s "
        f"content={res['content']!r}",
        flush=True,
    )
    assert "SIGMA7381" in res["content"], f"Multi-chunk needle failed: {res['content']!r}"
    print("  [PASS] Multi-chunk FP8 KV Needle passed!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs", type=str, default="1,2,4,8,16,32,64")
    ap.add_argument("--prefill", type=str, default="2048,4096,8192,16384")
    ap.add_argument("--mtp-checks", action="store_true")
    ap.add_argument("--needle-12k", action="store_true")
    ap.add_argument("--no-prefill", action="store_true")
    ap.add_argument("--no-decode", action="store_true")
    args = ap.parse_args()

    if args.needle_12k:
        run_multichunk_needle(12000)
    if args.mtp_checks:
        run_mtp_checks()
    if not args.no_decode:
        bs_list = [int(x) for x in args.bs.split(",") if x.strip()]
        run_bs_sweep(bs_list)
    if not args.no_prefill:
        pf_list = [int(x) for x in args.prefill.split(",") if x.strip()]
        run_prefill_sweep(pf_list)


if __name__ == "__main__":
    main()
