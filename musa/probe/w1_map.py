"""在全部专家×投影×行里搜索 w1[0,0,:32] 与 w1[0,320,:32] 的来源。"""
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
head = d["w1_e0_head"].flatten().to(torch.int32)
half = d["w1_e0_half"].flatten().to(torch.int32)
print("目标 head:", head[:8].tolist())
print("目标 half:", half[:8].tolist())

wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
_H = {}


def load(n):
    fn = os.path.join(M, wm[n])
    if fn not in _H:
        _H[fn] = safe_open(fn, framework="pt", device="cpu")
    return _H[fn].get_tensor(n)


res_h, res_f = [], []
for e in range(512):
    PRE = f"model.language_model.layers.0.mlp.experts.{e}."
    for name in ("gate_proj", "up_proj"):
        w = load(PRE + name + ".weight").to(torch.int32)      # [640, 1280]
        m_h = (w[:, :32] == head).all(dim=1).nonzero().flatten().tolist()
        m_f = (w[:, :32] == half).all(dim=1).nonzero().flatten().tolist()
        for r in m_h:
            res_h.append((e, name, r))
        for r in m_f:
            res_f.append((e, name, r))
print("head 命中:", res_h[:8] if res_h else "无")
print("half 命中:", res_f[:8] if res_f else "无")
