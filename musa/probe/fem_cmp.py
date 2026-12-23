"""比较第一 GEMM 后的 intermediate_cache1（按原始槽位）。"""
import glob
import json
import os
import shutil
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
    for f in glob.glob(f"{P}/fem_*.pt"):
        os.remove(f)


def send(n):
    body = {"model": "default", "prompt": ids[:n], "max_tokens": 1, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    return j["usage"]["prompt_tokens"]


def grab(tag):
    fs = sorted(glob.glob(f"{P}/fem_*.pt"))
    print(f"  {tag}: {[os.path.basename(f) for f in fs][:3]} 共 {len(fs)} 个")
    if not fs:
        return None
    shutil.copy(fs[0], f"{P}/FEM_{tag}.pt")
    return torch.load(fs[0])


clear()
send(51)
a = grab("A")
clear()
send(54)
b = grab("B")

if a is not None and b is not None:
    ca, cb = a["cache1"], b["cache1"]
    print("cache1 形状:", tuple(ca.shape), tuple(cb.shape),
          " num_tokens:", a["num_tokens"], b["num_tokens"], " topk:", a["topk"])
    n = min(ca.shape[0], cb.shape[0], 51 * 10)
    d = float((ca[:n] - cb[:n]).abs().max())
    s = float(ca[:n].abs().max())
    print(f"\n前 {n} 行（=51 token × topk10 槽位）最大差 = {d:.4e}  (幅值 {s:.4e})")
    print("判定:", "第一 GEMM 输出逐位相同 ✓ ⇒ 病因在第二 GEMM 或 act/quant"
          if d <= 1e-3 * max(s, 1e-12) else "第一 GEMM 输出不同 ✗ ⇒ 病因就是第一个 GEMM")
