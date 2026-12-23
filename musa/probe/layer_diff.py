"""layer-resolved prefix 一致性差分：同一 prompt 的 51 与 60 token 两次 prefill。"""
import glob
import json
import os
import urllib.request

from transformers import AutoTokenizer

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
URL = "http://127.0.0.1:31004/v1/completions"
D = "/home/mccuseradmin/s5000/probe/layers"
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)

TXT = ("今天下午天气很好，我们一起去公园散步，看到很多人在放风筝。回家的路上顺便买了点水果，"
       "苹果和香蕉都很新鲜，价格也不贵。晚饭后看了会儿电视，然后洗漱准备睡觉，明天还要早起。"
       "周末打算带孩子去郊区爬山，顺便看看秋天的红叶。")
ids = tok(TXT)["input_ids"]
print("语料 token 数 =", len(ids))

for f in glob.glob(f"{D}/*.pt"):
    os.remove(f)
os.makedirs(D, exist_ok=True)


def ask(idlist, tag):
    body = {"model": "default", "prompt": idlist, "max_tokens": 1, "temperature": 0.0}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    urllib.request.urlopen(r, timeout=600).read()
    print(f"  已发送 {tag}: {len(idlist)} token")


ask(ids[:51], "T=51")
ask(ids[:60], "T=60")

files = sorted(glob.glob(f"{D}/L*_T*.pt"))
print(f"落盘文件 {len(files)} 个")

first_bad = None
for L in range(48):
    f51 = f"{D}/L{L:02d}_T51.pt"
    f60 = f"{D}/L{L:02d}_T60.pt"
    if not (os.path.exists(f51) and os.path.exists(f60)):
        print(f"L{L:02d}: 缺文件")
        continue
    import torch
    a = torch.load(f51)["h"]
    b = torch.load(f60)["h"]
    n = min(a.shape[0], b.shape[0])
    d = float((a[:n] - b[:n]).abs().max())
    mag = float(a[:n].abs().max())
    rel = d / max(mag, 1e-12)
    flag = "OK" if d == 0.0 else ("~" if rel < 1e-3 else "DIVERGE")
    print(f"L{L:02d}: 前{n}行 最大差={d:.4e} 幅值={mag:.4e} 相对={rel:.3e} {flag}")
    if first_bad is None and rel > 1e-3:
        first_bad = L

print()
print("=== 第一个分歧层:", f"L{first_bad:02d}" if first_bad is not None else "无（全部逐位一致）", "===")
