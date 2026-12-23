"""prefill 无歧义测量：非流式 + max_tokens=1，盐前缀，warmup + N 次取中位数。"""
import argparse
import json
import random
import statistics
import string
import time
import urllib.request

MODEL = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=31004)
ap.add_argument("--chars", type=int, default=15000)
ap.add_argument("--runs", type=int, default=3)
args = ap.parse_args()

base = ("Distributed systems require careful attention to consistency, latency, and fault "
        "tolerance across many machines and network partitions. ")
body = (base * (args.chars // len(base) + 1))[: args.chars]


def run_once(tag):
    prompt = f"[{tag}] " + body
    payload = json.dumps({"model": MODEL, "prompt": prompt, "max_tokens": 1,
                          "ignore_eos": True, "temperature": 0, "stream": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/completions", data=payload,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read())
    dt = time.perf_counter() - t0
    return dt, int(d.get("usage", {}).get("prompt_tokens") or 0)


dt, pt = run_once("warmup")
print(f"warmup: {dt*1000:8.1f} ms  prompt={pt} tok", flush=True)
samples, npt = [], pt
for i in range(args.runs):
    dt, pt = run_once(f"{''.join(random.choices(string.ascii_letters, k=16))}-{i}")
    samples.append(dt)
    npt = pt
    print(f"  run{i+1}: {dt*1000:8.1f} ms  prompt={pt} tok", flush=True)
med = statistics.median(samples)
keep = [s for s in samples if abs(s - med) <= 0.25 * med] or samples
mean = statistics.fmean(keep)
print(f"\n中位数 {med*1000:.1f} ms | 平均(去异常) {mean*1000:.1f} ms "
      f"| 中位数口径 {npt/med:.0f} tok/s | 平均口径 {npt/mean:.0f} tok/s", flush=True)
