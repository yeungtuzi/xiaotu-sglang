"""同层比较第二个 GEMM 的输出（按计数器差=48 对齐 layer0）。"""
import glob
import json
import os
import re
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
    for f in glob.glob(f"{P}/fec3_*.pt") + glob.glob(f"{P}/fem_*.pt"):
        os.remove(f)


def send(n):
    body = {"model": "default", "prompt": ids[:n], "max_tokens": 1, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())["usage"]["prompt_tokens"]


def grab(pat):
    fs = glob.glob(f"{P}/{pat}")
    if not fs:
        return None, None
    fs.sort(key=lambda f: int(re.search(r"_(\d+)\.pt$", f).group(1)))
    f = fs[0]
    return os.path.basename(f), torch.load(f)


clear()
send(51)
na, A = grab("fec3_51_*.pt")
clear()
send(54)
nb, B = grab("fec3_54_*.pt")
print("fec3 首次调用:", na, "vs", nb)
if A is None or B is None:
    raise SystemExit("dump 缺失")

ca, cb = A["cache3"], B["cache3"]
m = min(ca.shape[0], cb.shape[0], 510)
d = (ca[:m] - cb[:m]).abs().max(dim=1).values
print(f"cache3(cache3 形状 {tuple(ca.shape)} vs {tuple(cb.shape)})")
print(f"前 {m} 行：完全相同 = {int((d == 0).sum())}/{m}  最大差 = {float(d.max()):.4e}  幅值 = {float(ca[:m].abs().max()):.4e}")
print("判定:", "第二 GEMM 因果 ✓ ⇒ 病因在 sum_reduce/combine"
      if float(d.max()) <= 1e-3 * max(float(ca[:m].abs().max()), 1e-9)
      else "第二 GEMM 非因果 ✗ ⇒ 病因 = down_proj GEMM")
