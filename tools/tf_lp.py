#!/usr/bin/env python3
"""tf_lp.py —— teacher-forced 平均 logprob（不依赖生成动态，纯打分）。

给定 input_ids 与切分点 K，返回 K..N-1 这段"真实续写"的平均/总 logprob。
这是模型的"预测能力"度量：数值正确时真实代码续写的平均 logprob 通常在 -0.3 ~ -1.5（nats/token）；
某个 kernel 数值错了，这个数会明显变差（-3 以下）。

用法（容器内）：python3 tf_lp.py <port> <ids.json> [K] [N]
"""
import json
import sys
import urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 31004
idsf = sys.argv[2] if len(sys.argv) > 2 else "ids_src.json"
K = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
N = int(sys.argv[4]) if len(sys.argv) > 4 else 1700

ids = json.load(open(idsf))["ids"][:N]
body = {
    "input_ids": ids,
    "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True},
    "return_logprob": True,
    "logprob_start_len": K,
}
req = urllib.request.Request(
    "http://127.0.0.1:%d/generate" % port,
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=900) as r:
    out = json.loads(r.read().decode())
lp = out["meta_info"]["input_token_logprobs"]
# sglang 返回从 logprob_start_len 起的 (logprob, token_id, text)
vals = [x[0] for x in lp if x[0] is not None]
n = len(vals)
print(json.dumps({
    "port": port, "K": K, "N": len(ids), "n_scored": n,
    "sum": sum(vals), "mean": sum(vals) / max(n, 1),
    "min": min(vals) if vals else None, "max": max(vals) if vals else None,
    "perplexity": pow(2.718281828459045, -sum(vals) / max(n, 1)),
}, ensure_ascii=False))
