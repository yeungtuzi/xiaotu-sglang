"""用 token id 构造前缀逐位一致的 51/54 请求，触发 layer0 MoE 转储。"""
import json
import urllib.request

from transformers import AutoTokenizer

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
URL = "http://127.0.0.1:31004/v1/completions"
TXT = ("今天下午天气很好，我们一起去公园散步，看到很多人在放风筝。回家的路上顺便买了些水果，"
       "苹果和香蕉都很新鲜，价格也不贵。晚饭后看了会儿电视，然后洗漱准备睡觉，明天还要早起上班。"
       "周末打算带孩子去郊区爬山，顺便看看秋天的红叶。")
ids = tok(TXT)["input_ids"]
print("总 token =", len(ids))
for n in (51, 54):
    body = {"model": "default", "prompt": ids[:n], "max_tokens": 1, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    print(f"ids[:{n}] -> prompt_tokens={j['usage']['prompt_tokens']}", flush=True)
