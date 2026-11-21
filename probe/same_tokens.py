"""同一批 token：decode 打分（生成时）vs prefill 打分（echo）。"""
import json
import math
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"


def post(body):
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=200).read())


P = "春天来了，公园里的樱花开得格外漂亮。人们三三两两走出家门，来到湖边散步。"
g = post({"model": "default", "prompt": P, "max_tokens": 24, "temperature": 0.0, "logprobs": 1})
gen = g["choices"][0]["text"]
lp_dec = [v for v in g["choices"][0]["logprobs"]["token_logprobs"] if isinstance(v, (int, float))]
print(f"生成 {len(lp_dec)} token, decode PPL={math.exp(-sum(lp_dec)/len(lp_dec)):.2f}")
print("生成文本:", repr(gen[:100]))

full = P + gen
e = post({"model": "default", "prompt": full, "max_tokens": 1, "temperature": 0.0,
          "echo": True, "logprobs": 1})
lp_all = [v for v in e["choices"][0]["logprobs"]["token_logprobs"] if isinstance(v, (int, float))]
n_p = e["usage"]["prompt_tokens"]
# 取最后 len(lp_dec) 个（对应生成的部分）
tail = lp_all[-len(lp_dec):]
print(f"整段 ptok={n_p}, prefill 打分尾部 {len(tail)} token PPL={math.exp(-sum(tail)/len(tail)):.2f}")
print(f"同一段: decode 平均logp={sum(lp_dec)/len(lp_dec):.3f}  prefill 平均logp={sum(tail)/len(tail):.3f}")
# 头几个对比
print("逐 token 对比（前 8 个）:")
for a, b in list(zip(lp_dec, tail))[:8]:
    print(f"  decode={a:8.3f}  prefill={b:8.3f}  diff={a-b:7.3f}")
