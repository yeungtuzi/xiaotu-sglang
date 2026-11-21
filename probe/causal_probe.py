#!/usr/bin/env python3
"""causal_probe.py —— 只发两次 prefill（L1 然后 L2），专供 QFNMX_CAUSAL_DUMP 逐层比对。

必须在服务就绪后**第一条**运行：它依赖"进程内第 1/2 次 prefill 批次"。
用法（在容器内）：python3 causal_probe.py ids.json 51 60
"""
import json
import sys
import urllib.request

ids = json.load(open(sys.argv[1]))["ids"]
L1 = int(sys.argv[2]) if len(sys.argv) > 2 else 51
L2 = int(sys.argv[3]) if len(sys.argv) > 3 else 60
PORT = int(sys.argv[4]) if len(sys.argv) > 4 else 31004


def flush():
    req = urllib.request.Request("http://127.0.0.1:%d/flush_cache" % PORT, data=b"{}",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status
    except Exception as e:
        return "flush_fail:%s" % e


def call(x):
    body = {
        "input_ids": x,
        "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True},
        "return_logprob": True,
        "logprob_start_len": 0,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:%d/generate" % PORT,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode())


print("flush:", flush())
a = call(ids[:L1])
print("L1 cached_tokens=", a["meta_info"].get("cached_tokens"))
print("flush:", flush())
b = call(ids[:L2])
print("L2 cached_tokens=", b["meta_info"].get("cached_tokens"))
la = [x[0] for x in a["meta_info"]["input_token_logprobs"]]
lb = [x[0] for x in b["meta_info"]["input_token_logprobs"]]
n = min(L1 - 1, len(la), len(lb))
d = [abs(la[k] - lb[k]) for k in range(1, n) if la[k] is not None and lb[k] is not None]
print("REQ L1=%d L2=%d  n=%d  max|diff|=%.6e" % (L1, L2, len(d), max(d) if d else -1))
print("L1 text out:", repr(a.get("text", ""))[:120])
print("L2 text out:", repr(b.get("text", ""))[:120])
