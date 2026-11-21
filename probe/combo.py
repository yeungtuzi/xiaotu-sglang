"""组合实验：前缀内容 vs 总长度。"""
import json
import math
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
FILL = ("今天下午天气很好，我们一起去公园散步，看到很多人在放风筝。回家的路上顺便买了些水果，"
        "苹果和香蕉都很新鲜，价格也不贵。晚饭后看了会儿电视，然后洗漱准备睡觉，明天还要早起上班。"
        "周末打算带孩子去郊区爬山，顺便看看秋天的红叶，应该很美。")
REP = "今天天气很好，我们去公园散步。"
T = "小明在图书馆借了一本关于天文学的书。"


def ppl(prompt):
    body = {"model": "default", "prompt": prompt, "max_tokens": 1,
            "temperature": 0.0, "echo": True, "logprobs": 1}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    lp = j["choices"][0]["logprobs"]
    vals = [x for x in lp["token_logprobs"] if x is not None]
    return (math.exp(-sum(vals) / len(vals)) if vals else float("nan")), len(lp["tokens"])


cases = [
    ("A 多样45+T", FILL[:80] + T),
    ("B 重复×2+多样45", REP * 2 + FILL[:80]),
    ("C 多样后25+重复2+T", FILL[40:80] + REP * 2 + T),
    ("D 多样前25+重复2+T", FILL[:40] + REP * 2 + T),
    ("E 重复×4", REP * 4),
    ("F 多样45+重复×3", FILL[:80] + REP * 3),
]
for tag, p in cases:
    v, n = ppl(p)
    print(f"[{tag:18s}] tokens={n:3d} PPL={v:10.2f} {'✅' if v < 300 else '❌'}", flush=True)
