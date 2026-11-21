"""同一 prompt 连发两次：第一次 triton 路径，第二次（前缀缓存命中）CK 路径。"""
import json
import math
import time
import urllib.request

from transformers import AutoTokenizer

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
URL = "http://127.0.0.1:31004/v1/completions"

SALT = str(int(time.time() * 1000))[-6:]  # 唯一盐，保证首次请求一定不命中缓存
TXT = (SALT + "今天下午天气很好，我们一起去公园散步，看到很多人在放风筝。回家的路上顺便买了些水果，"
       "苹果和香蕉都很新鲜，价格也不贵。晚饭后看了会儿电视，然后洗漱准备睡觉，明天还要早起上班。")
ids = tok(TXT)["input_ids"][:54]
print("prompt tokens =", len(ids), " 盐 =", SALT)


def run(tag):
    body = {"model": "default", "prompt": ids, "max_tokens": 1,
            "temperature": 0.0, "echo": True, "logprobs": 1}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    lp = j["choices"][0]["logprobs"]
    vals = [x for x in lp["token_logprobs"] if x is not None]
    v = math.exp(-sum(vals) / len(vals)) if vals else float("nan")
    print(f"{tag}: PPL={v:10.2f} {'✅' if v < 300 else '❌'}", flush=True)
    return v


a = run("第1次（无缓存/triton 路径）")
b = run("第2次（缓存命中/CK 路径）  ")
print(f"\n两次 PPL 比值 = {max(a,b)/min(a,b):.2f}x")
print("判定:", "两路径一致 ✓（CK 路径无辜）" if max(a,b)/min(a,b) < 3 else "两路径不一致 ✗（CK 路径有问题）")
