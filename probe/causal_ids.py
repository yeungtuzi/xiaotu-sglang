"""用 token id 构造 prompt，保证前缀逐位一致，再做因果性检验。"""
import json
import math
import urllib.request

from transformers import AutoTokenizer

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
URL = "http://127.0.0.1:31004/v1/completions"

TXT = ("今天下午天气很好，我们一起去公园散步，看到很多人在放风筝。回家的路上顺便买了些水果，"
       "苹果和香蕉都很新鲜，价格也不贵。晚饭后看了会儿电视，然后洗漱准备睡觉，明天还要早起上班。"
       "周末打算带孩子去郊区爬山，顺便看看秋天的红叶。")
ids = tok(TXT)["input_ids"]
print("总 token 数 =", len(ids))


def call(idlist):
    body = {"model": "default", "prompt": idlist, "max_tokens": 1,
            "temperature": 0.0, "echo": True, "logprobs": 1}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    lp = j["choices"][0]["logprobs"]
    vals = [x for x in lp["token_logprobs"] if x is not None]
    return vals, lp["tokens"]


for n in (51, 54, 57, 60):
    if n > len(ids):
        continue
    sub = ids[:n]
    vals, toks = call(sub)
    v = math.exp(-sum(vals) / len(vals)) if vals else float("nan")
    print(f"tokens={n:3d} PPL={v:10.2f} {'✅' if v < 300 else '❌'}", flush=True)

# 因果性：n=51 与 n=60 的前 51 个 token 的 logprob 是否一致
v51, _ = call(ids[:51])
v60, _ = call(ids[:60])
if len(v51) >= 51 and len(v60) >= 51:
    a, b = v51[:51], v60[:51]
    d = max(abs(x - y) for x, y in zip(a, b))
    print(f"\n前 51 个 token 的 logprob 最大差 = {d:.4e}")
    print("因果性:", "✓ 一致" if d < 1e-3 else ("✗ 违反" if d > 0.1 else "~ 微小差异"))
