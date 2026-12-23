"""用不同内容测阈值：判断是结构性还是内容相关。"""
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
for tag, unit, n_list in (("重复中文", REP, (2, 3, 4, 5, 6)), ("英文", EN, (1, 2, 3, 4))):
    for k in n_list:
        p = unit * k
        v, n = ppl(p)
        flag = "✅" if v < 200 else "❌"
        print(f"[{tag}] ×{k} tokens={n:3d} PPL={v:10.2f} {flag}", flush=True)
