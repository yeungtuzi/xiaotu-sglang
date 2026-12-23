#!/usr/bin/env python3
"""并发解码吞吐扫描：对每个 bs 同时发 bs 个请求，测聚合吞吐；
并用两次不同 new_tokens 的边际法扣掉 prefill，得到"纯解码"吞吐。
用法：python3 bench_bs.py <port> <ids.json> --bs 1 4 8 ... [--n 4096] [--new 128] [--base 64]
"""
import argparse, json, threading, time, urllib.request

def one(port, ids, new, out, idx):
    body = {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": new, "ignore_eos": True}}
    req = urllib.request.Request("http://127.0.0.1:%d/generate" % port, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        json.load(urllib.request.urlopen(req, timeout=3600))
        out[idx] = time.perf_counter() - t0
    except Exception as e:
        out[idx] = None
        print("  req %d failed: %s" % (idx, e))

def run(port, ids, bs, new):
    out = [0.0] * bs
    ths = [threading.Thread(target=one, args=(port, ids, new, out, i)) for i in range(bs)]
    t0 = time.perf_counter()
    for t in ths: t.start()
    for t in ths: t.join()
    wall = time.perf_counter() - t0
    if any(v is None for v in out):
        return None, wall
    return bs * new / wall, wall

ap = argparse.ArgumentParser()
ap.add_argument("port", type=int)
ap.add_argument("ids")
ap.add_argument("--bs", nargs="+", type=int, default=[1, 4, 8, 16, 32, 64, 128, 192, 256])
ap.add_argument("--n", type=int, default=4096)
ap.add_argument("--new", type=int, default=128)
ap.add_argument("--base", type=int, default=64)
a = ap.parse_args()
ids = json.load(open(a.ids))["ids"][: a.n]
print("prompt_tokens=%d  new=%d  base=%d" % (len(ids), a.new, a.base))
print("%6s %12s %12s %12s %10s" % ("bs", "total tok/s", "pure-decode", "wall(s)", "note"))
for bs in a.bs:
    t_hi, w_hi = run(a.port, ids, bs, a.new)
    t_lo, w_lo = run(a.port, ids, bs, a.base)
    if t_hi is None or t_lo is None:
        print("%6d %12s %12s %12.1f %10s" % (bs, "-", "-", w_hi or 0, "FAIL"))
        continue
    pure = bs * (a.new - a.base) / (w_hi - w_lo) if w_hi > w_lo else float("nan")
    note = "" if a.new >= a.base else "bad"
    print("%6d %12.1f %12.1f %12.1f %10s" % (bs, t_hi, pure, w_hi, note))
