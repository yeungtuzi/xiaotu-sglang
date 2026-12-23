"""干净协议跑 51/54，比较 fused_experts 收到的路由输入。"""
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
    for f in glob.glob(f"{P}/fe_*.pt"):
        os.remove(f)


def send(n):
    body = {"model": "default", "prompt": ids[:n], "max_tokens": 1, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    return j["usage"]["prompt_tokens"]


clear()
nA = send(51)
fs = sorted(glob.glob(f"{P}/fe_*.pt"))
print(f"A(51): tokens={nA} dumps={[os.path.basename(f) for f in fs]}")
if fs:
    shutil.copy(fs[0], f"{P}/FE_A.pt")
    dA = torch.load(fs[0])
    print("  hidden", tuple(dA["hidden"].shape), " topk_ids", tuple(dA["topk_ids"].shape),
          " w1", dA["w1_shape"], " w2", dA["w2_shape"])
clear()
nB = send(54)
fs = sorted(glob.glob(f"{P}/fe_*.pt"))
print(f"B(54): tokens={nB} dumps={[os.path.basename(f) for f in fs]}")
if fs:
    shutil.copy(fs[0], f"{P}/FE_B.pt")

if os.path.exists(f"{P}/FE_A.pt") and os.path.exists(f"{P}/FE_B.pt"):
    A = torch.load(f"{P}/FE_A.pt")
    B = torch.load(f"{P}/FE_B.pt")
    n = min(A["topk_ids"].shape[0], B["topk_ids"].shape[0], 51)
    dh = float((A["hidden"][:n] - B["hidden"][:n]).abs().max())
    di = int((A["topk_ids"][:n] != B["topk_ids"][:n]).sum())
    dw = float((A["topk_weights"][:n] - B["topk_weights"][:n]).abs().max())
    print(f"\n前 {n} 行：")
    print(f"  hidden     最大差 = {dh:.4e}")
    print(f"  topk_ids   不同元素 = {di}")
    print(f"  topk_weights 最大差 = {dw:.4e}")
    print("判定:", "路由输入逐位相同 ✓ ⇒ 问题在 fused_experts 内部"
          if di == 0 and dw == 0 and dh == 0 else "路由输入不同 ✗ ⇒ 问题在输入构造")
