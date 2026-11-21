"""真实负载 prefill：用源码文件拼接成 prompt，非流式+max_tokens=1，warmup+5 次。"""
import argparse
import glob
import json
import random
import statistics
import string
import time
import urllib.request

MODEL = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=31004)
ap.add_argument("--chars", type=int, default=60000)
ap.add_argument("--runs", type=int, default=5)
ap.add_argument("--no-salt", action="store_true", help="服务已 --disable-radix-cache 时不需要盐")
args = ap.parse_args()

files = []
for pat in ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/*.py",
            "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/**/*.py"):
    files.extend(glob.glob(pat, recursive=True))
files.sort()
buf = []
total = 0
for f in files:
    try:
        t = open(f, encoding="utf-8", errors="ignore").read()
    except Exception:
        continue
    buf.append(f"\n# ==== {f} ====\n" + t)
    total += len(t)
    if total >= args.chars * 1.2:
        break
body = "".join(buf)[: args.chars]
print(f"prompt 来源: {len(buf)} 个源码文件, {len(body)} chars", flush=True)


def run_once(tag):
    prompt = body if args.no_salt else f"[{tag}]\n" + body
    payload = json.dumps({"model": MODEL, "prompt": prompt, "max_tokens": 1,
                          "ignore_eos": True, "temperature": 0, "stream": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/completions", data=payload,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read())
    return time.perf_counter() - t0, int(d.get("usage", {}).get("prompt_tokens") or 0), d["choices"][0]["text"][:40]


dt, pt, txt = run_once("warmup")
print(f"warmup: {dt*1000:8.1f} ms  prompt={pt} tok  out={txt!r}", flush=True)
samples, npt = [], pt
for i in range(args.runs):
    tag = "nosalt" if args.no_salt else "".join(random.choices(string.ascii_letters, k=20)) + f"-{i}"
    dt, pt, txt = run_once(tag)
    samples.append(dt)
    npt = pt
    print(f"  run{i+1}: {dt*1000:8.1f} ms  prompt={pt} tok", flush=True)
med = statistics.median(samples)
keep = [s for s in samples if abs(s - med) <= 0.25 * med] or samples
mean = statistics.fmean(keep)
sd = statistics.pstdev(keep) if len(keep) > 1 else 0.0
print(f"\n样本(ms): {[round(s*1000,1) for s in samples]}", flush=True)
print(f"有效: {[round(s*1000,1) for s in keep]} (剔除 {len(samples)-len(keep)})", flush=True)
print(f"中位数 {med*1000:.1f} ms ⇒ {npt/med:.0f} tok/s | "
      f"平均 {mean*1000:.1f}±{sd*1000:.1f} ms ⇒ {npt/mean:.0f} tok/s", flush=True)
