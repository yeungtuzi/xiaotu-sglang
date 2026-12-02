#!/usr/bin/env python3
"""Reproducible E2E decode benchmark (bs=1 and bs=4) for SGLang server."""
import concurrent.futures
import json
import sys
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:31010/generate"
MAX_NEW = int(sys.argv[2]) if len(sys.argv) > 2 else 128

PROMPTS = [
    "Write a concise Python implementation of a lock-free ring buffer and explain memory ordering considerations in detail.",
    "Explain the architecture of modern GPU tensor cores, warp specialization, and how FP8 blockwise quantization reduces memory bandwidth.",
    "Describe how NUMA-aware memory allocation and thread pinning prevent cross-socket interconnects from bottlenecking Mixture-of-Experts inference.",
    "Compare speculative decoding with multi-token prediction (MTP) heads, focusing on verification latency, acceptance length, and KV-cache layout.",
]


def send_req(prompt, max_new_tokens):
    payload = {
        "text": prompt,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": True,
        },
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        res = json.loads(resp.read().decode())
    dt = time.perf_counter() - t0
    meta = res.get("meta_info", {})
    return {
        "dt": dt,
        "prompt_tokens": meta.get("prompt_tokens", 0),
        "completion_tokens": meta.get("completion_tokens", 0),
        "e2e_latency": meta.get("e2e_latency", dt),
        "spec_verify_ct": meta.get("spec_verify_ct", 0),
        "spec_accept_len": meta.get("spec_accept_length", None),
        "text_head": res.get("text", "")[:80],
    }


def run_bs1(trial_idx):
    r = send_req(PROMPTS[trial_idx % len(PROMPTS)], MAX_NEW)
    tok = r["completion_tokens"]
    tps = tok / r["dt"] if r["dt"] > 0 else 0.0
    ms = 1000.0 / tps if tps > 0 else 0.0
    extra = ""
    if r["spec_verify_ct"]:
        acc = tok / r["spec_verify_ct"]
        extra = f" verify_ct={r['spec_verify_ct']} accept_len={acc:.2f}"
    print(
        f"[BS=1 trial={trial_idx}] prompt={r['prompt_tokens']} gen={tok} "
        f"wall={r['dt']:.3f}s tps={tps:.2f} tok/s ({ms:.2f} ms/tok){extra}",
        flush=True,
    )
    return tps


def run_bs4(trial_idx):
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(send_req, PROMPTS[(trial_idx + i) % 4], MAX_NEW) for i in range(4)]
        results = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tot_tok = sum(r["completion_tokens"] for r in results)
    agg_tps = tot_tok / wall if wall > 0 else 0.0
    per_stream = agg_tps / 4.0
    vct = sum(r["spec_verify_ct"] for r in results)
    extra = ""
    if vct:
        extra = f" avg_accept_len={tot_tok / vct:.2f}"
    print(
        f"[BS=4 trial={trial_idx}] tot_gen={tot_tok} wall={wall:.3f}s "
        f"agg_tps={agg_tps:.2f} tok/s (per_stream={per_stream:.2f} tok/s){extra}",
        flush=True,
    )
    return agg_tps


def main():
    print(f"Benchmarking {URL} max_new_tokens={MAX_NEW}", flush=True)
    # Warmup
    w = send_req(PROMPTS[0], 16)
    print(f"[WARMUP] gen={w['completion_tokens']} wall={w['dt']:.3f}s head={w['text_head']!r}", flush=True)

    bs1_tps = [run_bs1(i) for i in range(2)]
    bs4_tps = [run_bs4(i) for i in range(2)]
    print(
        f"[SUMMARY] BS=1 avg={sum(bs1_tps)/len(bs1_tps):.2f} tok/s (trials={[round(x,2) for x in bs1_tps]}) | "
        f"BS=4 agg avg={sum(bs4_tps)/len(bs4_tps):.2f} tok/s (trials={[round(x,2) for x in bs4_tps]})",
        flush=True,
    )


if __name__ == "__main__":
    main()
