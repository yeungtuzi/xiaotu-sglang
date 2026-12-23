"""固定总长 ~55，改变"多样段"长度。"""
import json
import math
import urllib.request

URL = "http://127.0.0.1:31004/v1/completions"
FILL = ("今天下午天气很好，我们一起去公园散步，看到很多人在放风筝。回家的路上顺便买了些水果，"
        "苹果和香蕉都很新鲜，价格也不贵。晚饭后看了会儿电视，然后洗漱准备睡觉，明天还要早起上班。"
        "周末打算带孩子去郊区爬山，顺便看看秋天的红叶，应该很美。")
REP = "今天天气很好，我们去公园散步。"


def ppl(prompt):
    body = {"model": "default", "prompt": prompt, "max_tokens": 1,
            "temperature": 0.0, "echo": True, "logprobs": 1}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    lp = j["choices"][0]["logprobs"]
    vals = [x for x in lp["token_logprobs"] if x is not None]
    return (math.exp(-sum(vals) / len(vals)) if vals else float("nan")), len(lp["tokens"])


for n_chars, reps in ((40, 5), (50, 4), (60, 3), (70, 2), (75, 2), (80, 1)):
    p = FILL[:n_chars] + REP * reps
    v, nt = ppl(p)
    print(f"多样{n_chars:3d}字 + 重复×{reps}  tokens={nt:3d} PPL={v:10.2f} {'✅' if v < 300 else '❌'}", flush=True)
