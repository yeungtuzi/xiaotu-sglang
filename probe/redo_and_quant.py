"""重发 51/54 生成 dump，再用真实 cache1 测 quant 因果性。"""
import glob
import json
import os
import sys
import urllib.request

import torch
from transformers import AutoTokenizer

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.kernels.ops.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_8bit,
)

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
    return json.loads(urllib.request.urlopen(r, timeout=300).read())["usage"]["prompt_tokens"]


clear()
send(51)
f51 = sorted(glob.glob(f"{P}/fem_51_*.pt"), key=lambda f: int(f.rsplit("_", 1)[1][:-3]))[0]
A = torch.load(f51)["cache1"]
clear()
send(54)
f54 = sorted(glob.glob(f"{P}/fem_54_*.pt"), key=lambda f: int(f.rsplit("_", 1)[1][:-3]))[0]
B = torch.load(f54)["cache1"]
print("cache1:", os.path.basename(f51), tuple(A.shape), "|", os.path.basename(f54), tuple(B.shape))


def run(x):
    return sglang_per_token_group_quant_8bit(
        x=x.to("musa").to(torch.bfloat16), dst_dtype=torch.float8_e4m3fn,
        group_size=128, fuse_silu_and_mul=True, enable_v2=True,
    )


qa, sa = run(A)
qb, sb = run(B)
n = A.shape[0]
d = float((qa[:n].float() - qb[:n].float()).abs().max())
s = float(qa[:n].float().abs().max())
ds = float((sa[:n] - sb[:n]).abs().max())
print(f"[真实数据] 输出前 {n} 行差 = {d:.4e} (幅值 {s:.4e})  scale 差 = {ds:.4e}")
print("判定:", "quant 因果 ✓" if d <= 1e-3 * max(s, 1e-12) and ds <= 1e-6 else "quant 非因果 ✗")

pad = torch.empty(65151, A.shape[1], dtype=torch.bfloat16, device="musa").normal_()
C = torch.cat([A.to("musa").to(torch.bfloat16), pad], 0)
qc, sc = run(C)
d2 = float((qa[:n].float() - qc[:n].float()).abs().max())
ds2 = float((sa[:n] - sc[:n]).abs().max())
print(f"[加 65151 行垃圾] 输出差 = {d2:.4e}  scale 差 = {ds2:.4e}")
print("判定:", "padding 无影响 ✓" if d2 <= 1e-3 * max(s, 1e-12) and ds2 <= 1e-6
      else "padding 行会污染前面结果 ⇒ 根因！")
