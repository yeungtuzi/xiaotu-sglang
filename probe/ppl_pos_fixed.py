"""固定目标位置，只改变其后的长度：区分"位置"vs"总长"。"""
import json
import math
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
TARGET = "小明在图书馆借了一本关于天文学的书"
S = ["今天下午天气很好，我们一起去公园散步，看到很多人在放风筝。",
     "回家的路上顺便买了些水果，苹果和香蕉都很新鲜，价格也不贵。",
     "晚饭后看了会儿电视，然后洗漱准备睡觉，明天还要早起上班。",
     "周末打算带孩子去郊区爬山，顺便看看秋天的红叶，应该很美。",
     "医生说最近要多休息，少熬夜，按时吃饭，身体才能慢慢恢复。"]
TAIL = "后来我们又聊了些别的，时间不早了就各自回家。"


def ppl(prompt):
    body = {"model": "default", "prompt": prompt, "max_tokens": 1,
            "temperature": 0.0, "echo": True, "logprobs": 1}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    lp = j["choices"][0]["logprobs"]
    vals = [x for x in lp["token_logprobs"] if x is not None]
    return (math.exp(-sum(vals) / len(vals)) if vals else float("nan")), len(lp["tokens"])


# 目标位置固定在 2 段填充之后；改变尾部长度
for k in range(0, 4):
    p = "".join(S[:2]) + TARGET + "。" + TAIL * k
    v, n = ppl(p)
    print(f"目标位置固定 尾部×{k} tokens={n:3d} PPL={v:9.2f}", flush=True)
