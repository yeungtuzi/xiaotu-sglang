"""重复文本在不同长度下是否也崩（区分长度 vs 内容）。"""
import json
import math
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"


def ppl(prompt):
    body = {"model": "default", "prompt": prompt, "max_tokens": 1,
            "temperature": 0.0, "echo": True, "logprobs": 1}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    lp = j["choices"][0]["logprobs"]
    vals = [x for x in lp["token_logprobs"] if x is not None]
    return (math.exp(-sum(vals) / len(vals)) if vals else float("nan")), len(lp["tokens"])


REP = "今天天气很好，我们去公园散步。"
EN = "The weather is nice today, so we went for a walk in the park. "
for k in (6, 7, 8, 10, 12):
    v, n = ppl(REP * k)
    print(f"[重复中文] ×{k:2d} tokens={n:3d} PPL={v:10.2f} {'✅' if v < 200 else '❌'}", flush=True)
for k in (4, 5, 6):
    v, n = ppl(EN * k)
    print(f"[英文]     ×{k:2d} tokens={n:3d} PPL={v:10.2f} {'✅' if v < 200 else '❌'}", flush=True)
