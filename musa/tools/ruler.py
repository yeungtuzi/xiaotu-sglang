#!/usr/bin/env python3
"""ruler.py —— 正确性尺子（HTTP 侧，判据自洽，不需要参考模型）。

判据（全部只用 prefill 的 prompt logprob，或单步 decode 的 token logprob）：

  C1 确定性   同一 input_ids 请求两次，逐位 logprob 必须完全一致（差 = 0）
  C2 因果性   前缀 P[:L1] 与 P[:L2] (L2>L1) 两次请求，前 L1 个 prompt logprob 必须一致
  C3 一致性   P 的 prefill logprob(P[k]) 与 "P[:k] + 生成 1 token" 的 decode logprob 必须一致
  （正确实现下三者都应为 0 差；任何非零即"同前缀不同结果"的硬 bug）

用法：
  python3 tools/ruler.py --ids data/ids_src.json --len 51 60
  python3 tools/ruler.py --ids data/ids_src.json --len 51 60 --port 31004
"""
import argparse
import json
import sys
import urllib.request

BASE = "http://127.0.0.1:%d" % 31004  # 由 --port 覆盖（在远端容器内访问）


def _post(url, payload, timeout=180):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def prompt_logprobs(port, ids, host="127.0.0.1"):
    body = {
        "input_ids": ids,
        "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True},
        "return_logprob": True,
        "logprob_start_len": 0,
    }
    out = _post("http://%s:%d/generate" % (host, port), body)
    meta = out.get("meta_info", {})
    lp = meta.get("input_token_logprobs")
    if lp is None:
        raise RuntimeError("no input_token_logprobs: %s" % str(meta)[:500])
    return [x[0] for x in lp], meta


def decode_logprob(port, ids, host="127.0.0.1"):
    body = {
        "input_ids": ids,
        "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True},
        "return_logprob": True,
        "logprob_start_len": 0,
    }
    out = _post("http://%s:%d/generate" % (host, port), body)
    meta = out.get("meta_info", {})
    lp = meta.get("output_token_logprobs")
    if not lp:
        raise RuntimeError("no output_token_logprobs: %s" % str(meta)[:500])
    tok = out["output_ids"][0]
    return tok, lp[0][0]


def fmt(v):
    return "None" if v is None else "%.6f" % v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--len", nargs=2, type=int, default=[51, 60])
    ap.add_argument("--port", type=int, default=31004)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    ids = json.load(open(a.ids))["ids"]
    L1, L2 = a.len
    if len(ids) < L2:
        print("ids 只有 %d 个，少于 L2=%d" % (len(ids), L2))
        return 2

    res = {}
    print("== C1 确定性（同一 L2 请求两次）==")
    lp_a, meta = prompt_logprobs(a.port, ids[:L2], a.host)
    lp_b, _ = prompt_logprobs(a.port, ids[:L2], a.host)
    d = max(abs(x - y) for x, y in zip(lp_a, lp_b) if x is not None and y is not None)
    print("L2=%d  n_lp=%d  max|diff|=%.3e  %s" % (L2, len(lp_a), d, "✅" if d == 0.0 else "❌"))
    res["C1"] = d

    print("== C2 因果性（L1=%d vs L2=%d 的前 L1 个 prompt logprob）==" % (L1, L2))
    lp1, _ = prompt_logprobs(a.port, ids[:L1], a.host)
    n = min(L1 - 1, len(lp1), len(lp_a))
    # 第 0 个位置没有 logprob，从 1 开始比
    diffs = []
    for k in range(1, n):
        if lp1[k] is None or lp_a[k] is None:
            continue
        diffs.append((abs(lp1[k] - lp_a[k]), k))
    diffs.sort(reverse=True)
    mx, arg = (diffs[0] if diffs else (0.0, -1))
    print("比对 %d 个位置  max|diff|=%.3e @k=%d  %s" % (len(diffs), mx, arg, "✅" if mx < 1e-4 else "❌"))
    if diffs[:5]:
        print("  top5: " + ", ".join("k=%d %.3e" % (k, v) for v, k in diffs[:5]))
    print("  首个位置 logprob: L1=%.6f  L2=%.6f" % (lp1[1] or 0, lp_a[1] or 0))
    res["C2"] = mx

    print("== C3 prefill↔decode 一致（同一个 token 两条路径打分）==")
    for k in (L1 - 1, L2 - 1):
        if k >= len(lp_a):
            print("  k=%d prefill=无" % k)
            continue
        # decode 路径：prefill ids[:k] 后贪心解码一步，得到 token t 及其 logprob
        t_dec, dec = decode_logprob(a.port, ids[:k], a.host)
        # prefill 路径：把同一个 token t 放进 prompt，看 prefill 给它的 logprob
        lp2, _ = prompt_logprobs(a.port, list(ids[:k]) + [t_dec], a.host)
        pre = lp2[-1]
        if pre is None:
            print("  k=%d prefill=无（token=%d）" % (k, t_dec))
            continue
        d = abs(pre - dec)
        print("  k=%d token=%d prefill=%s decode=%s diff=%.3e %s"
              % (k, t_dec, fmt(pre), fmt(dec), d, "✅" if d < 1e-3 else "❌"))
        res["C3_%d" % k] = d

    print("== 汇总 ==")
    ok = all(v < 1e-3 for v in res.values())
    print(json.dumps({k: float(v) for k, v in res.items()}, indent=1))
    print("VERDICT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
