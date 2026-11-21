"""同一段文本放在 prompt 开头 vs 结尾，比较 PPL。"""
import json
import math
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
TARGET = "小明在图书馆借了一本关于天文学的书"
FILL_A = "今天下午天气很好，我们一起去公园散步，看到很多人在放风筝。"
FILL_B = "回家的路上顺便买了些水果，苹果和香蕉都很新鲜，价格也不贵。"
FILL_C = "晚饭后看了会儿电视，然后洗漱准备睡觉，明天还要早起上班。"


def ppl(prompt):
    body = {"model": "default", "prompt": prompt, "max_tokens": 1,
            "temperature": 0.0, "echo": True, "logprobs": 1}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    lp = j["choices"][0].get("logprobs")
    toks = lp["tokens"] if lp else []
    lps = lp["token_logprobs"] if lp else []
    vals = [x for x in lps if x is not None]
    if not vals:
        return None, len(toks)
    return math.exp(-sum(vals) / len(vals)), len(toks)


cases = {
    "目标在开头": TARGET + "。" + FILL_A + FILL_B + FILL_C,
    "目标在结尾": FILL_A + FILL_B + FILL_C + TARGET + "。",
    "目标单独": TARGET + "。",
}
for tag, p in cases.items():
    v, n = ppl(p)
    print(f"[{tag}] tokens={n} PPL={v:.2f}" if v else f"[{tag}] tokens={n} PPL=None", flush=True)
