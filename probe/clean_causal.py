"""干净复核：A(51) → 删dump → B(54) → 比较前 51 行。"""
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
    for f in glob.glob(f"{P}/moe_x_*.pt") + glob.glob(f"{P}/moe_y_*.pt"):
        os.remove(f)


def send(n):
    body = {"model": "default", "prompt": ids[:n], "max_tokens": 1, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=300).read())
    return j["usage"]["prompt_tokens"]


def grab(tag):
    xs = sorted(glob.glob(f"{P}/moe_x_*.pt"))
    ys = sorted(glob.glob(f"{P}/moe_y_*.pt"))
    print(f"  {tag}: x={[os.path.basename(f) for f in xs]} y={[os.path.basename(f) for f in ys]}")
    if not xs or not ys:
        return None, None
    a = torch.load(xs[0])["x"].float()
    b = torch.load(ys[0])["y"].float()
    shutil.copy(xs[0], f"{P}/CLEAN_{tag}_x.pt")
    shutil.copy(ys[0], f"{P}/CLEAN_{tag}_y.pt")
    return a, b


clear()
print("A: 51 token"); nA = send(51); print("  prompt_tokens =", nA)
xA, yA = grab("A")
clear()
print("B: 54 token"); nB = send(54); print("  prompt_tokens =", nB)
xB, yB = grab("B")

if xA is not None and xB is not None:
    m = min(xA.shape[0], xB.shape[0], 51)
    dx = float((xA[:m] - xB[:m]).abs().max())
    print(f"\nx 前 {m} 行最大差 = {dx:.4e}   |x|max={float(xA[:m].abs().max()):.4e}")
    print("  ⇒", "x 因果 ✓" if dx < 1e-3 * max(float(xA[:m].abs().max()), 1e-9) else "x 非因果 ✗")
if yA is not None and yB is not None:
    m = min(yA.shape[0], yB.shape[0], 51)
    dy = float((yA[:m] - yB[:m]).abs().max())
    print(f"y 前 {m} 行最大差 = {dy:.4e}   |y|max={float(yA[:m].abs().max()):.4e}")
    print("  ⇒", "y 因果 ✓（MoE 清白！）" if dy < 1e-3 * max(float(yA[:m].abs().max()), 1e-9) else "y 非因果 ✗（MoE 有责）")
