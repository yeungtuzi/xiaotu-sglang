"""并发 decode 聚合吞吐：N 路并发、每路固定 token 数，测总 tok/s。"""
import argparse
import json
import threading
import time
import urllib.request

MODEL = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=31004)
ap.add_argument("--conc", type=int, default=8)
ap.add_argument("--outlen", type=int, default=256)
args = ap.parse_args()

prompt = "Write a detailed technical explanation of distributed systems. " * 20
res = []
lock = threading.Lock()


def one(i):
    body = json.dumps({"model": MODEL, "prompt": f"[s{i}] " + prompt, "max_tokens": args.outlen,
                       "ignore_eos": True, "temperature": 0, "stream": True}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    tf = None
    n = 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            p = line[6:].strip()
            if p == b"[DONE]":
                break
            try:
                d = json.loads(p)
            except Exception:
                continue
            if d.get("choices") and d["choices"][0].get("text"):
                if tf is None:
                    tf = time.time()
                n += 1
    with lock:
        res.append((t0, tf, time.time(), n))


# warmup
one(0)
res.clear()
t0 = time.time()
ths = [threading.Thread(target=one, args=(i,)) for i in range(args.conc)]
for t in ths:
    t.start()
for t in ths:
    t.join()
wall = time.time() - t0
tot = sum(r[3] for r in res)
gen = sum(r[2] - r[1] for r in res if r[1])
print(f"conc={args.conc} outlen={args.outlen}: wall={wall:.2f}s tokens={tot} "
      f"aggregate={tot/wall:.1f} tok/s  per-stream={tot/gen/args.conc if gen else 0:.1f} tok/s", flush=True)
