#!/usr/bin/env python3
"""bench_decode.py —— 单流 decode 基准（ds41f）

口径：同一 prompt 发两次请求（gen=g1、g2），
  per_token = (t2 - t1) / (g2 - g1)   # 扣掉 prefill/固定开销
  decode_tok/s = 1 / per_token
默认 g1=32, g2=160, prompt=64 tokens。

用法：python3.10 bench_decode.py --ids /h/ids_20k.json --plen 64 --g1 32 --g2 160 --port 31010
"""
import argparse, json, time, urllib.request


def gen(port, ids, n, host="127.0.0.1", timeout=900):
    body = {
        "input_ids": ids,
        "sampling_params": {"max_new_tokens": n, "temperature": 0.0, "ignore_eos": True},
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
    ap.add_argument("--plen", type=int, default=64)
    ap.add_argument("--g1", type=int, default=32)
    ap.add_argument("--g2", type=int, default=160)
    ap.add_argument("--port", type=int, default=31010)
    ap.add_argument("--repeat", type=int, default=2)
    a = ap.parse_args()
    pool = json.load(open(a.ids))["ids"]
    ids = pool[: a.plen]

    # 预热
    gen(a.port, ids, 8)
    best = None
    for i in range(a.repeat):
        t1 = gen(a.port, ids, a.g1)
        t2 = gen(a.port, ids, a.g2)
        per = (t2 - t1) / (a.g2 - a.g1)
        tps = 1.0 / per if per > 0 else 0.0
        print(f"  trial{i+1}: t({a.g1})={t1:.2f}s t({a.g2})={t2:.2f}s "
              f"per_token={per*1000:.1f} ms  decode={tps:.2f} tok/s", flush=True)
        if best is None or tps > best:
            best = tps
    print(f"=> 单流 decode 最好 {best:.2f} tok/s（prompt={a.plen}）")


if __name__ == "__main__":
    main()
