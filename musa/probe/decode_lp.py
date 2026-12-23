"""生成时的 logprob（走 decode 路径）vs prefill 打分的 PPL，判断哪条路径坏。"""
import json
import math
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
q = "春天来了，公园里的樱花开得格外漂亮。人们三三两两走出家门，来到湖边散步。"
body = {"model": "default", "prompt": q, "max_tokens": 40, "temperature": 0.0, "logprobs": 1}
r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                           headers={"Content-Type": "application/json"})
j = json.loads(urllib.request.urlopen(r, timeout=150).read())
lp = j["choices"][0]["logprobs"]["token_logprobs"]
vals = [v for v in lp if isinstance(v, (int, float))]
print("生成文本:", repr(j["choices"][0]["text"][:120]))
print(f"生成 token 数={len(vals)} 平均logp={sum(vals)/len(vals):.3f} "
      f"PPL={math.exp(-sum(vals)/len(vals)):.2f}")
