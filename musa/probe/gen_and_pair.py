"""发一个 51 token 请求生成 dump，然后做同调用配对验证。"""
import glob
import json
import os
import re
import subprocess
import urllib.request

P = "/home/mccuseradmin/s5000/probe"
for f in glob.glob(f"{P}/fem_*.pt") + glob.glob(f"{P}/fec2_*.pt"):
    os.remove(f)

from transformers import AutoTokenizer  # noqa: E402

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
TXT = ("今天下午天气很好，我们一起去公园散步，看到很多人在放风筝。回家的路上顺便买了些水果，"
       "苹果和香蕉都很新鲜，价格也不贵。晚饭后看了会儿电视，然后洗漱准备睡觉，明天还要早起上班。"
       "周末打算带孩子去郊区爬山，顺便看看秋天的红叶。")
ids = tok(TXT)["input_ids"]
body = {"model": "default", "prompt": ids[:51], "max_tokens": 1, "temperature": 0.0}
r = urllib.request.Request("http://127.0.0.1:31004/v1/completions",
                           data=json.dumps(body).encode(),
                           headers={"Content-Type": "application/json"})
print("prompt_tokens =", json.loads(urllib.request.urlopen(r, timeout=300).read())["usage"]["prompt_tokens"])
print("fem:", len(glob.glob(f"{P}/fem_51_*.pt")), " fec2:", len(glob.glob(f"{P}/fec2_51_*.pt")))
subprocess.run([ "/root/.virtualenvs/sglang-default/bin/python", "-u", f"{P}/pair_check.py"])
