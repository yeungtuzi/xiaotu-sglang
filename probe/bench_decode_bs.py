#!/usr/bin/env python3
"""Decode throughput + [eng-t] decomposition at bs=1/4/16 on the live server.

For each batch size it sends `bs` concurrent 64-token requests, measures the
aggregate tok/s, and slices the server log between two markers so the [eng-t]
lines produced by that batch can be attributed exactly (no guessing).

Usage (inside the container, server already up on :31010):
    python3.10 probe/bench_decode_bs.py --bs 1,4,16 --rounds 3 --tokens 64
"""

import argparse
import json
import re
import statistics
import threading
import time
import urllib.request

URL = "http://127.0.0.1:31010/generate"
LOG = "/h/probe/ds41f_dec12.log"
PAT = re.compile(
    r"\[eng-t\] pre=([\d.]+) \(copy=([\d.]+) sync=([\d.]+)\) call=([\d.]+) "
    r"post=([\d.]+) ms/layer \| step=([\d.]+)ms moe40=([\d.]+)ms rest=([\d.]+)ms"
)


def one(prompt_tokens: int, max_tokens: int) -> dict:
    body = {
        "text": "salt " + "a " * (prompt_tokens - 1),
        "sampling_params": {
            "max_new_tokens": max_tokens,
            "min_new_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
        },
    }
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        data = json.loads(r.read())
    return {"wall": time.perf_counter() - t0, "data": data}


def run_batch(bs: int, tokens: int, prompt: int) -> tuple[float, int]:
    out = []
    lock = threading.Lock()

    def worker():
        r = one(prompt, tokens)
        with lock:
            out.append(r)

    ths = [threading.Thread(target=worker) for _ in range(bs)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = time.perf_counter() - t0
    total = sum(len(r["data"].get("output_ids") or r["data"].get("text", "")) for r in out)
    return wall, total


def log_len() -> int:
    try:
        with open(LOG, "r", errors="ignore") as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        return 0


def slice_eng(start: int, end: int) -> list[dict]:
    rows = []
    try:
        with open(LOG, "r", errors="ignore") as f:
            for i, line in enumerate(f):
                if i < start or i >= end:
                    continue
                m = PAT.search(line)
                if m:
                    rows.append(
                        dict(
                            pre=float(m.group(1)), copy=float(m.group(2)), sync=float(m.group(3)),
                            call=float(m.group(4)), post=float(m.group(5)),
                            step=float(m.group(6)), moe40=float(m.group(7)), rest=float(m.group(8)),
                        )
                    )
    except FileNotFoundError:
        pass
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs", default="1,4,16")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--prompt", type=int, default=16)
    args = ap.parse_args()

    bs_list = [int(x) for x in args.bs.split(",")]
    print(f"{'bs':>3}{'tok/s':>9}{'step_ms':>9}{'pre':>7}{'call':>7}{'post':>7}{'rest':>8}{'sync':>7}")
    summary = {}
    for bs in bs_list:
        rates, rows = [], []
        for _ in range(args.rounds):
            start = log_len()
            wall, total = run_batch(bs, args.tokens, args.prompt)
            end = log_len()
            rates.append(total / wall)
            rows.extend(slice_eng(start, end))
        tok_s = statistics.median(rates)
        if rows:
            med = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
        else:
            med = dict(pre=0, copy=0, sync=0, call=0, post=0, step=0, moe40=0, rest=0)
        summary[bs] = dict(tok_s=tok_s, samples=len(rows), **med)
        print(f"{bs:>3}{tok_s:>9.1f}{med['step']:>9.1f}{med['pre']:>7.2f}{med['call']:>7.2f}"
              f"{med['post']:>7.2f}{med['rest']:>8.1f}{med['sync']:>7.2f}", flush=True)
    print("\n[SUMMARY] " + json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
