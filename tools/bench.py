#!/usr/bin/env python3
"""bench.py —— 用户口径的速度基准（真实完整源码总结任务）。

口径：
  * 载荷 = 真实完整源码（默认取 SGLang 树里的真实文件拼到目标 token 数）
  * 预热 W 次，再测 R=5 次，去掉最高/最低各 1 次，剩余取均值（trimmed mean）
  * prefill 速度 = prompt_tokens / TTFT（首 token 时刻 - 请求发出时刻）
  * decode 速度 = (completion_tokens-1) / (末 token 时刻 - 首 token 时刻)
  * 固定 greedy、固定 max_tokens、ignore_eos

用法（容器内）：
  python3 bench.py <port> <ids.json> [--runs 5] [--warmup 1] [--n 4096] [--new 64]
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request


def post_stream(port, body, timeout=1800):
    req = urllib.request.Request(
        "http://127.0.0.1:%d/generate" % port,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    t_last = None
    n_chunk = 0
    meta = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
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
            n_chunk += 1
            if obj.get("meta_info"):
                meta = obj["meta_info"]
    t_end = time.perf_counter()
    return {
        "t0": t0,
        "ttft": (t_first - t0) if t_first else None,
        "gen_span": (t_last - t_first) if (t_first and t_last) else None,
        "total": t_end - t0,
        "n_chunk": n_chunk,
        "meta": meta or {},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("ids")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    a = ap.parse_args()

    ids = json.load(open(a.ids))["ids"][: a.n]
    body = {
        "input_ids": ids,
        "sampling_params": {
            "max_new_tokens": a.new,
            "temperature": 0.0,
            "ignore_eos": True,
        },
        "stream": True,
        "return_logprob": False,
    }
    rows = []
    for i in range(a.warmup + a.runs):
        r = post_stream(a.port, body)
        m = r["meta"]
        pt = m.get("prompt_tokens") or len(ids)
        ct = m.get("completion_tokens") or a.new
        pre = pt / r["ttft"] if r["ttft"] else float("nan")
        dec = (ct - 1) / r["gen_span"] if r["gen_span"] else float("nan")
        tag = "warmup" if i < a.warmup else "run%d" % (i - a.warmup + 1)
        rows.append({"tag": tag, "pt": pt, "ct": ct, "ttft": r["ttft"],
                     "gen": r["gen_span"], "total": r["total"],
                     "prefill_tps": pre, "decode_tps": dec})
        print(json.dumps(rows[-1]))
    meas = rows[a.warmup:]
    if len(meas) >= 4:
        trimmed = sorted(meas, key=lambda x: x["total"])[1:-1]
        how = "trimmed(去最高/最低)"
    else:
        trimmed = meas
        how = "mean"
    out = {
        "prompt_tokens": meas[0]["pt"],
        "new_tokens": meas[0]["ct"],
        "runs": len(meas),
        "prefill_tps": round(statistics.mean(x["prefill_tps"] for x in trimmed), 1),
        "decode_tps": round(statistics.mean(x["decode_tps"] for x in trimmed), 2),
        "total_s": [round(x["total"], 3) for x in meas],
        "aggregate": how,
    }
    print("=== SUMMARY ===")
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
