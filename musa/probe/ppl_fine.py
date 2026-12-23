"""精细扫描总长度阈值。"""
import json
import math
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
TARGET = "小明在图书馆借了一本关于天文学的书"
FILL = ("今天下午天气很好，我们一起去公园散步，看到很多人在放风筝。回家的路上顺便买了些水果，"
        "苹果和香蕉都很新鲜，价格也不贵。晚饭后看了会儿电视，然后洗漱准备睡觉，明天还要早起上班。"
        "周末打算带孩子去郊区爬山，顺便看看秋天的红叶，应该很美。")


def ppl(prompt):
    body = {"model": "default", "prompt": prompt, "max_tokens": 1,
            "temperature": 0.0, "echo": True, "logprobs": 1}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    lp = j["choices"][0]["logprobs"]
    vals = [x for x in lp["token_logprobs"] if x is not None]
    return (math.exp(-sum(vals) / len(vals)) if vals else float("nan")), len(lp["tokens"])


for n in (60, 65, 70, 75, 80, 85, 90, 100, 110, 120, 140):
    p = FILL[:n] + TARGET + "。"
    v, nt = ppl(p)
    flag = "✅" if v < 200 else "❌"
    print(f"填充{n:3d}字 → tokens={nt:3d} PPL={v:10.2f} {flag}", flush=True)
