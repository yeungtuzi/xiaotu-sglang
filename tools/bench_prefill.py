#!/usr/bin/env python3
"""bench_prefill.py —— ds41f prefill 基准（默认口径：max_new_tokens=1 + 无前缀缓存）。

用法（容器内）：
  python3.10 bench_prefill.py --ids /h/ids_20k.json --len 600 2048 8192 --port 31010
  python3.10 bench_prefill.py --ids /h/ids_20k.json --len 2048 --port 31010 --repeat 2

口径说明：
  * 端到端时间 = 请求发出 → 首个响应（含 1 个 output token 的 decode，可忽略）；
  * 吞吐 = 真实 prompt token 数 / 端到端时间（❌ 不用请求的 len，ids 不够时会被截断）；
  * `--repeat k` 时第一个样本标记为 cold（含 JIT/页缓存冷启），报中位数时只用后面样本；
  * 必须 `--disable-radix-cache`（否则命中前缀缓存，prefill 会被虚高）。
"""
import argparse
import json
import statistics
import time
import urllib.request


def one(port, ids, host="127.0.0.1", timeout=900):
    body = {
        "input_ids": ids,
        "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True},
        "return_logprob": False,
    }
    req = urllib.request.Request(
        "http://%s:%d/generate" % (host, port),
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        json.loads(r.read().decode())
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="/h/ids_20k.json")
    ap.add_argument("--len", nargs="+", type=int, default=[2048])
    ap.add_argument("--port", type=int, default=31010)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()

    all_ids = json.load(open(a.ids))["ids"]
    print("ids 池大小 = %d" % len(all_ids), flush=True)
    for n in a.len:
        ids = all_ids[:n]
        real = len(ids)
        rows = []
        for i in range(a.repeat):
            dt = one(a.port, ids, a.host)
            rows.append(dt)
            tag = "cold" if (i == 0 and a.repeat > 1) else "warm"
            print("  n_req=%-6d n_real=%-6d trial%d(%s) e2e=%.2fs => %.1f tok/s"
                  % (n, real, i + 1, tag, dt, real / dt), flush=True)
        if a.repeat > 1:
            warm = rows[1:]
            med = statistics.median(warm)
            print("=> n=%d  warm 中位 %.2fs  %.1f tok/s（%d 个样本；cold=%.2fs）"
                  % (real, med, real / med, len(warm), rows[0]), flush=True)
        else:
            print("=> n=%d  %.2fs  %.1f tok/s" % (real, rows[0], real / rows[0]), flush=True)


if __name__ == "__main__":
    main()