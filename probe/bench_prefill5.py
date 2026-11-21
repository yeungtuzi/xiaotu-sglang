"""prefill 严格测量：warmup + 随机盐防 prefix cache，跑 N 次，去异常值给平均。"""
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
ap.add_argument("--payload", type=int, default=15000)
ap.add_argument("--runs", type=int, default=5)
ap.add_argument("--max-tokens", type=int, default=4)   # 只测 prefill
args = ap.parse_args()

body_text = ("The following is a technical document about distributed systems and hardware "
             "acceleration. " * 400)[: args.payload]
salt = "".join(random.choices(string.ascii_letters, k=16))


def run_once(tag: str):
    prompt = f"[{tag}] " + body_text
    body = json.dumps({"model": MODEL, "prompt": prompt, "max_tokens": args.max_tokens,
                       "ignore_eos": True, "temperature": 0, "stream": True,
                       "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    tf = None
    ntok = 0
    prompt_tokens = 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            p = line[6:].strip()
            if p == b"[DONE]":
                break
            if tf is None:
                tf = time.time()
            try:
                d = json.loads(p)
            except Exception:
                continue
            if d.get("choices") and d["choices"][0].get("text"):
                ntok += 1
            if d.get("usage"):
                prompt_tokens = int(d["usage"].get("prompt_tokens") or 0)
    return tf - t0, ntok, prompt_tokens


pf, nt, pt = run_once("warmup")
print(f"warmup: prefill={pf*1000:.0f} ms out_tok={nt} prompt_tok={pt}", flush=True)

samples = []
for i in range(args.runs):
    dt, nt, pt = run_once(f"{salt}-{i}-{random.random()}")
    samples.append(dt)
    print(f"  run{i+1}: {dt*1000:8.1f} ms  (out {nt} tok, prompt {pt} tok)", flush=True)

med = statistics.median(samples)
keep = [s for s in samples if abs(s - med) <= 0.25 * med]        # 去掉偏离中位数 >25% 的异常值
if not keep:
    keep = samples
mean = statistics.fmean(keep)
sd = statistics.pstdev(keep) if len(keep) > 1 else 0.0
print(f"\n样本(ms): {[round(s*1000,1) for s in samples]}", flush=True)
print(f"有效样本: {[round(s*1000,1) for s in keep]}  (剔除 {len(samples)-len(keep)} 个)", flush=True)
print(f"平均 prefill = {mean*1000:.1f} ms ± {sd*1000:.1f}  "
      f"⇒  {prompt_tokens/mean:.0f} tok/s (基于 {prompt_tokens} prompt tokens)", flush=True)
