#!/usr/bin/env python3
"""Milestone-1 measurement driver (one restart, three answers).

Runs against a server started with ``tools/run_milestone1.sh`` (production dec10
config + routing dump + op timing). Produces, in one pass:

1. warmup that builds the CPU engine (first request is ~3 min, not a slowdown);
2. ``bs=1`` and ``bs=4`` steady-state decode rates (median of repeated rounds)
   so the baseline claim (56.5 ms/step, 46.26 tok/s) is re-measured on the same
   binary that will be used for the hot-expert work;
3. a correctness text per round, so a numeric regression shows up immediately.

The routing trace and per-op timings are collected server-side by the launch
script; this driver only needs to generate the traffic.

Usage (inside ``sgl52run``, after ``curl 127.0.0.1:31010/health`` returns 200):

    python3 probe/bench_milestone1.py --rounds 3 --tokens 64
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.request

URL = "http://127.0.0.1:31010/generate"
MODEL = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
PROMPT = "Explain in detail how modern superscalar out-of-order CPU pipelines execute instructions:"


def post(payload, timeout=600):
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def one(tokenizer, prompt: str, max_new: int) -> tuple[float, int, str]:
    ids = tokenizer.encode(prompt)
    t0 = time.perf_counter()
    res = post(
        {
            "input_ids": ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": max_new,
                "ignore_eos": True,
            },
        }
    )
    dt = time.perf_counter() - t0
    n = res["meta_info"]["completion_tokens"]
    return dt, n, res["text"][:60]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--warm-tokens", type=int, default=8)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

    # Warmup builds the qfnmx CPU engine and the KV/attn workspaces. It is slow
    # (~3 min) by design; every later request is the steady state we measure.
    t0 = time.perf_counter()
    dt, n, txt = one(tok, "The capital of France is", args.warm_tokens)
    print(f"[WARM] {dt:.1f}s for {n} tok text={txt!r}", flush=True)
    print(f"[WARM] wall={time.perf_counter() - t0:.1f}s", flush=True)

    bs1 = []
    for r in range(args.rounds):
        dt, n, txt = one(tok, PROMPT, args.tokens)
        tps = n / dt
        bs1.append(tps)
        print(
            f"[BS1 r{r}] {dt:.3f}s {n} tok {tps:.2f} tok/s "
            f"({dt / n * 1000:.1f} ms/tok) text={txt!r}",
            flush=True,
        )

    bs4 = []
    for r in range(args.rounds):
        import threading

        outs = [None] * 4

        def worker(i):
            outs[i] = one(tok, f"Question {i}: {PROMPT}", args.tokens)

        t0 = time.perf_counter()
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        total = sum(o[1] for o in outs if o)
        agg = total / wall
        bs4.append(agg)
        print(
            f"[BS4 r{r}] wall={wall:.3f}s total={total} tok agg={agg:.2f} tok/s "
            f"text0={outs[0][2]!r}",
            flush=True,
        )

    m1 = statistics.median(bs1)
    m4 = statistics.median(bs4)
    print(f"\n[SUMMARY] bs=1 median {m1:.2f} tok/s ({1000 / m1:.1f} ms/tok)")
    print(f"[SUMMARY] bs=4 median {m4:.2f} tok/s")
    print(f"[SUMMARY] baseline to beat: bs=1 17.7 tok/s (56.5 ms/step), bs=4 46.26 tok/s")

    # A rough sanity gate: the re-measurement must land in the same ballpark as
    # the documented baseline, otherwise the environment changed and the run is
    # not comparable (op timing on costs a few %).
    ok = 10.0 <= m1 <= 30.0 and 25.0 <= m4 <= 70.0
    print(f"[{'OK ' if ok else 'FAIL'}] within the expected baseline band")
    print("ALL PASS" if ok else "1 FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
