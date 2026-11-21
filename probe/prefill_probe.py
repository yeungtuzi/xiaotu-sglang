"""轻量 prefill 探针：一次 ~13.5K 请求，max_new_tokens=1，按墙钟算 tok/s。"""
import argparse
import json
import time
import urllib.request

FILLER = (
    "The quick brown fox jumps over the lazy dog while the engineer documents "
    "the memory subsystem behaviour under sustained load. "
)

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=31004)
ap.add_argument("--tokens", type=int, default=13500)
ap.add_argument("--repeat", type=int, default=2)
a = ap.parse_args()

prompt = FILLER * (a.tokens * 4 // len(FILLER) + 1)
for i in range(a.repeat):
    payload = {
        "text": prompt + f" salt-{i}-{time.time()}",
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 1, "ignore_eos": True},
    }
    body = json.dumps(payload).encode()
    t0 = time.time()
    req = urllib.request.Request(
        f"http://127.0.0.1:{a.port}/generate",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.load(r)
    dt = time.time() - t0
    n = out.get("meta_info", {}).get("prompt_tokens", -1)
    print(f"[PREFILL] run{i} tokens={n} wall={dt:.2f}s tok_s={n / dt:.0f}")
