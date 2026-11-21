"""45 token 前缀 + 不同尾部，看谁触发。"""
import json
import math
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
FILL = ("今天下午天气很好，我们一起去公园散步，看到很多人在放风筝。回家的路上顺便买了些水果，"
        "苹果和香蕉都很新鲜，价格也不贵。晚饭后看了会儿电视，然后洗漱准备睡觉，明天还要早起上班。"
        "周末打算带孩子去郊区爬山，顺便看看秋天的红叶，应该很美。")
P = FILL[:80]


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
    ("原前缀 45", P),
    ("+TARGET(天文)", P + "小明在图书馆借了一本关于天文学的书。"),
    ("+重复句", P + "今天天气很好，我们去公园散步。"),
    ("+其他短句", P + "他说这句话的时候声音很低。"),
    ("+标点补齐", P + "。" * 12),
    ("+同一句尾", P + "明天还要早起上班。"),
]
for tag, p in cases:
    v, n = ppl(p)
    print(f"[{tag:16s}] tokens={n:3d} PPL={v:10.2f} {'✅' if v < 300 else '❌'}", flush=True)
