"""用模型自己生成的自然文本做底稿，分段计算 prefill PPL（排除首 token 干扰）。"""
import json
import math
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"


def post(body):
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=200).read())


gen = post({"model": "default", "max_tokens": 300, "temperature": 0.0,
            "prompt": "高铁改变了中国人的出行方式。它的发展经历了"})["choices"][0]["text"]
print("底稿前缀:", repr(gen[:80]), flush=True)
# 按字符比例取不同长度
for frac in (0.25, 0.5, 0.75, 1.0):
    text = gen[: int(len(gen) * frac)]
    e = post({"model": "default", "prompt": text, "max_tokens": 1, "temperature": 0.0,
              "echo": True, "logprobs": 1})
    lp = [v for v in e["choices"][0]["logprobs"]["token_logprobs"] if isinstance(v, (int, float))]
    n = e["usage"]["prompt_tokens"]
    body_all = math.exp(-sum(lp) / len(lp)) if lp else float("nan")
    body_tail = math.exp(-sum(lp[8:]) / len(lp[8:])) if len(lp) > 12 else float("nan")
    print(f"frac={frac:.2f} ptok={n:4d} PPL(全部)={body_all:8.2f} PPL(跳过前8)={body_tail:7.2f}",
          flush=True)
