"""用 dump 里的 w1 头部字节定位它到底是 checkpoint 的哪个专家。"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

P = "/home/mccuseradmin/s5000/probe"
M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
cands = {}
for f in glob.glob(f"{P}/fem_*.pt"):
    m = re.search(r"_(\d+)\.pt$", f)
    if m:
        cands[int(m.group(1))] = f
d = torch.load(cands[min(cands)])
print("键:", list(d.keys()))
print("w1_shape:", d.get("w1_shape"))
head = d["w1_e0_head"].flatten()
half = d["w1_e0_half"].flatten()
print("w1[0,0,:32] =", head[:16].tolist())
print("w1[0,I,:32] =", half[:16].tolist())
print("topk_ids[0] =", d["topk_ids"][0].tolist())

wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
_H = {}


def load(n):
    fn = os.path.join(M, wm[n])
    if fn not in _H:
        _H[fn] = safe_open(fn, framework="pt", device="cpu")
    return _H[fn].get_tensor(n)


hits = []
for e in range(512):
    PRE = f"model.language_model.layers.0.mlp.experts.{e}."
    for name in ("gate_proj", "up_proj"):
        w = load(PRE + name + ".weight").to(torch.int32)
        h0 = w[0, :32].flatten()
        if torch.equal(h0, head):
            hits.append((e, name, "row0"))
        hI = w[320, :32].flatten() if w.shape[0] > 320 else None
        if hI is not None and torch.equal(hI, half):
            hits.append((e, name, "row320"))
print("命中:", hits if hits else "无（w1[0] 不等于任何 checkpoint 专家的第 0 行）")
