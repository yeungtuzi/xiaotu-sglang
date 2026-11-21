"""冷 prefill 探针：随机前缀（打散前缀缓存），测真实冷吞吐。"""
import argparse
import json
import time
import urllib.request
import uuid

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=31004)
ap.add_argument("--chars", type=int, default=53948)
ap.add_argument("--repeat", type=int, default=2)
a = ap.parse_args()

FILLER = (
    "The quick brown fox jumps over the lazy dog while the engineer documents "
    "the memory subsystem behaviour under sustained load. "
)
for i in range(a.repeat):
    head = f"doc-{uuid.uuid4().hex} :: "
    body = head + (FILLER * (a.chars // len(FILLER) + 1))[: a.chars]
    payload = {
        "text": body,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 1, "ignore_eos": True},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{a.port}/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    dt = time.time() - t0
    n = out.get("meta_info", {}).get("prompt_tokens", -1)
    print(f"[COLD_PREFILL] run{i} tokens={n} wall={dt:.2f}s tok_s={n / dt:.0f}")
