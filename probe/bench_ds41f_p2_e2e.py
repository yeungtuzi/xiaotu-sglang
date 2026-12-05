#!/usr/bin/env python3
"""E2E throughput & parity benchmark for DeepSeek-V4.1-Flash-1017 on S5000 GPU 4."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import threading
import time
import urllib.request

DEFAULT_MODEL = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
PROMPT = "Explain in detail how modern superscalar out-of-order CPU pipelines execute instructions:"


def post_generate(url: str, input_ids: list[int], max_new: int, timeout: int = 600) -> dict:
    payload = {
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": max_new,
            "ignore_eos": True,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_one(url: str, tokenizer, prompt: str, max_new: int) -> tuple[float, int, str]:
    ids = tokenizer.encode(prompt)
    t0 = time.perf_counter()
    res = post_generate(url, ids, max_new)
    dt = time.perf_counter() - t0
    n = int(res["meta_info"]["completion_tokens"])
    return dt, n, str(res["text"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:31040/generate")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--warm-tokens", type=int, default=8)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # Warmup ensures lazy CPU/hot-pool state is initialized if deferred past capture
    w_dt, w_n, w_txt = run_one(args.url, tok, "The capital of France is", args.warm_tokens)
    print(f"[{args.tag}] WARM dt={w_dt:.2f}s n={w_n} txt={w_txt[:60]!r}", flush=True)

    bs1_tps: list[float] = []
    bs1_ms: list[float] = []
    bs1_texts: list[str] = []
    for r in range(args.rounds):
        dt, n, txt = run_one(args.url, tok, PROMPT, args.tokens)
        tps = n / dt
        ms_tok = (dt / max(1, n)) * 1000.0
        bs1_tps.append(tps)
        bs1_ms.append(ms_tok)
        bs1_texts.append(txt)
        print(
            f"[{args.tag}] BS1 r{r}: {dt:.3f}s n={n} {tps:.2f} tok/s ({ms_tok:.2f} ms/tok) "
            f"sha={hashlib.sha1(txt.encode('utf-8')).hexdigest()[:10]} txt={txt[:60]!r}",
            flush=True,
        )

    bs4_agg_tps: list[float] = []
    bs4_texts_r0: list[str] = []
    for r in range(args.rounds):
        outs: list[tuple[float, int, str] | None] = [None] * 4

        def worker(i: int) -> None:
            outs[i] = run_one(args.url, tok, f"Question {i}: {PROMPT}", args.tokens)

        t0 = time.perf_counter()
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        total = sum(o[1] for o in outs if o is not None)
        agg = total / wall
        bs4_agg_tps.append(agg)
        if r == 0:
            bs4_texts_r0 = [o[2] if o is not None else "" for o in outs]
        t0_txt = outs[0][2][:60] if outs[0] is not None else ""
        print(
            f"[{args.tag}] BS4 r{r}: wall={wall:.3f}s total={total} agg={agg:.2f} tok/s txt0={t0_txt!r}",
            flush=True,
        )

    summary = {
        "tag": args.tag,
        "warm_dt_s": round(w_dt, 3),
        "warm_tokens": w_n,
        "warm_text": w_txt,
        "bs1_tps_rounds": [round(v, 3) for v in bs1_tps],
        "bs1_ms_tok_rounds": [round(v, 3) for v in bs1_ms],
        "bs1_median_tps": round(float(statistics.median(bs1_tps)), 3),
        "bs1_median_ms_tok": round(float(statistics.median(bs1_ms)), 3),
        "bs1_r0_text": bs1_texts[0] if bs1_texts else "",
        "bs1_r0_sha1": hashlib.sha1((bs1_texts[0] if bs1_texts else "").encode("utf-8")).hexdigest()[:16],
        "bs4_agg_tps_rounds": [round(v, 3) for v in bs4_agg_tps],
        "bs4_median_agg_tps": round(float(statistics.median(bs4_agg_tps)), 3),
        "bs4_r0_req0_text": bs4_texts_r0[0] if bs4_texts_r0 else "",
        "bs4_r0_req0_sha1": hashlib.sha1((bs4_texts_r0[0] if bs4_texts_r0 else "").encode("utf-8")).hexdigest()[:16],
    }
    print(
        f"\n[{args.tag} SUMMARY] bs1_med={summary['bs1_median_tps']:.2f} tok/s "
        f"({summary['bs1_median_ms_tok']:.2f} ms/tok) | bs4_med={summary['bs4_median_agg_tps']:.2f} tok/s",
        flush=True,
    )
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"[{args.tag} SUMMARY] wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
