"""同层比较 cache1 / cache2 / cache3（计数器差=48 配 layer0）。"""
import glob
import json
import os
import re
import urllib.request

import torch
from transformers import AutoTokenizer

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
P = "/home/mccuseradmin/s5000/probe"
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
URL = "http://127.0.0.1:31004/v1/completions"
TXT = ("今天下午天气很好，我们一起去公园散步，看到很多人在放风筝。回家的路上顺便买了些水果，"
       "苹果和香蕉都很新鲜，价格也不贵。晚饭后看了会儿电视，然后洗漱准备睡觉，明天还要早起上班。"
       "周末打算带孩子去郊区爬山，顺便看看秋天的红叶。")
ids = tok(TXT)["input_ids"]


def clear():
    for pat in ("fem_", "fec2_", "fec3_"):
        for f in glob.glob(f"{P}/{pat}*.pt"):
            os.remove(f)


def send(n):
    body = {"model": "default", "prompt": ids[:n], "max_tokens": 1, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())["usage"]["prompt_tokens"]


def grab(tag):
    out = {}
    for pat, key in (("fem", "cache1"), ("fec2", "cache2"), ("fec3", "cache3")):
        fs = glob.glob(f"{P}/{pat}_{tag}_*.pt")
        if not fs:
            out[key] = None
            continue
        fs.sort(key=lambda f: int(re.search(r"_(\d+)\.pt$", f).group(1)))
        out[key] = (int(re.search(r"_(\d+)\.pt$", fs[0]).group(1)), torch.load(fs[0])[key])
    return out


clear()
send(51)
A = grab(51)
clear()
send(54)
B = grab(54)

for k in ("cache1", "cache2", "cache3"):
    a, b = A[k], B[k]
    if a is None or b is None:
        print(f"{k}: dump 缺失 (A={a is not None} B={b is not None})"); continue
    ca, cb = a[1], b[1]
    n = min(ca.shape[0], cb.shape[0])
    n = min(n, 510)
    d = float((ca[:n].float() - cb[:n].float()).abs().max())
    s = float(ca[:n].float().abs().max())
    print(f"{k}: ctr {a[0]} vs {b[0]}  shape {tuple(ca.shape)} vs {tuple(cb.shape)}  "
          f"前 {n} 行差={d:.4e} 幅值={s:.4e}  {'✓ 因果' if d <= 1e-3*max(s,1e-12) else '✗'}")
