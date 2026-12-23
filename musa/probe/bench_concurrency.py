"""并发 decode 吞吐：C 个并发请求，测聚合 tok/s。"""
import argparse
import json
import threading
import time
import urllib.request


def one(port, prompt, n_decode, idx, results):
    url = f"http://127.0.0.1:{port}/generate"
    body = {
        "text": prompt,
        "sampling_params": {
            "max_new_tokens": n_decode,
            "temperature": 0.0,
            "ignore_eos": True,
        },
    }
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1200) as r:
        out = json.loads(r.read())
    dt = time.perf_counter() - t0
    meta = out.get("meta_info", {})
    ct = meta.get("completion_tokens", 0)
    results[idx] = (ct, dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=31004)
    ap.add_argument("--payload", type=int, default=15000)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--conc", type=int, default=8)
    a = ap.parse_args()
    prompt = ("The quick brown fox jumps over the lazy dog. " * (a.payload // 45 + 1))[
        : a.payload
    ]
    # 每个请求加 salt，避免前缀缓存命中
    prompts = [f"[{i}] " + prompt for i in range(a.conc)]

    res = [None] * a.conc
    ths = [
        threading.Thread(target=one, args=(a.port, prompts[i], a.n, i, res))
        for i in range(a.conc)
    ]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    total_ct = sum(r[0] for r in res if r)
    slowest = max(r[1] for r in res if r)
    print(
        f"conc={a.conc} n={a.n} total_tokens={total_ct} wall={slowest:.2f}s "
        f"=> aggregate {total_ct/slowest:.1f} tok/s "
        f"(per-seq {total_ct/slowest/a.conc:.2f} tok/s)",
        flush=True,
    )


main()
