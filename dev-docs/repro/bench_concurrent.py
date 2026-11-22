#!/usr/bin/env python3
"""并发 decode 吞吐：同时发 c 个请求，统计聚合 tok/s（对比 bs=1 串联）。"""
import json
import sys
import threading
import time
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 31004
CONC = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["1", "2", "3"])]
NPROMPT = int(sys.argv[3]) if len(sys.argv) > 3 else 512
NEW = int(sys.argv[4]) if len(sys.argv) > 4 else 128

ids = json.load(open("ids_big.json"))["ids"][:NPROMPT]


def one(out, idx):
    body = {
        "input_ids": ids,
        "sampling_params": {"max_new_tokens": NEW, "temperature": 0.0, "ignore_eos": True},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as f:
        d = json.loads(f.read().decode())
    out[idx] = d["meta_info"].get("completion_tokens", NEW)


for c in CONC:
    out = [0] * c
    ths = [threading.Thread(target=one, args=(out, i)) for i in range(c)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    dt = time.perf_counter() - t0
    tot = sum(out)
    print(f"并发 {c}: {tot} tokens / {dt:.2f}s = {tot/dt:.2f} tok/s 聚合 "
          f"(每请求 {tot/dt/c:.2f})", flush=True)
    time.sleep(2)
