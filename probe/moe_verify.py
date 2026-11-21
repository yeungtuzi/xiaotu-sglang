"""用真实 checkpoint 权重重算 layer0 MoE，与生产输出对比。"""
import json
import os
import struct

import torch
from safetensors import safe_open

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
P = "/home/mccuseradmin/s5000/probe"
DEV = "cpu"
torch.set_grad_enabled(False)

wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
PRE = "model.language_model.layers.0.mlp."


_H = {}


def load(name):
    fn = os.path.join(M, wm[name])
    if fn not in _H:
        _H[fn] = safe_open(fn, framework="pt", device=DEV)
    return _H[fn].get_tensor(name)


FP4 = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])


def dequant(w, s):
    lo = (w & 0x0F).long()
    hi = ((w >> 4) & 0x0F).long()
    vals = torch.empty(w.shape[:-1] + (w.shape[-1] * 2,), dtype=torch.float32)
    vals[..., 0::2] = FP4[lo & 0x7] * torch.where(lo >= 8, -1.0, 1.0)
    vals[..., 1::2] = FP4[hi & 0x7] * torch.where(hi >= 8, -1.0, 1.0)
    sc = torch.pow(2.0, s.float() - 127.0).repeat_interleave(32, dim=-1)
    return vals * sc


import glob as _g
_yf = sorted(_g.glob(f"{P}/moe_y_*.pt"), key=os.path.getmtime)[-1]
print("dump file:", _yf)
_xf = _yf.replace("moe_y_", "moe_x_")
x = torch.load(_yf.replace("moe_y_", "moe_x_"))["x"].float()
y = torch.load(_yf)["y"].float()  # [T,2560]
print("x", tuple(x.shape), "y", tuple(y.shape))

router = load(PRE + "gate.weight").float()
print("router", tuple(router.shape))
logits = x @ router.T
top_w_raw, top_i = torch.topk(logits, 10, dim=-1)
VAR = os.environ.get("W_VARIANT", "renorm")
if VAR == "renorm":
    top_w = torch.softmax(top_w_raw, dim=-1)
else:
    allw = torch.softmax(logits, dim=-1)
    top_w = torch.gather(allw, 1, top_i)
print("variant:", VAR)
print("top_i[0]", top_i[0].tolist())

# 逐行重算（只取 topk 专家）
outs = []
for t in range(1):
    acc = torch.zeros(2560)
    for j in range(10):
        e = int(top_i[t, j])
        g = dequant(load(PRE + f"experts.{e}.gate_proj.weight"),
                    load(PRE + f"experts.{e}.gate_proj.weight_scale"))
        u = dequant(load(PRE + f"experts.{e}.up_proj.weight"),
                    load(PRE + f"experts.{e}.up_proj.weight_scale"))
        d = dequant(load(PRE + f"experts.{e}.down_proj.weight"),
                    load(PRE + f"experts.{e}.down_proj.weight_scale"))
        a = torch.nn.functional.silu(g @ x[t]) * (u @ x[t])
        acc += float(top_w[t, j]) * (d @ a)
    outs.append(acc)
    if t == 0:
        print("  第一行专家重算完成")
mine = torch.stack(outs)
y = y[:1]

# shared expert（模型卡片：保持 BF16，无需反量化）
sh_names = [k for k in wm if PRE + "shared_expert" in k and k.endswith(".weight")]
print("\nshared_expert 张量:", [k.replace(PRE, "") for k in sh_names][:6])
g = load(PRE + "shared_expert.gate_proj.weight").float()
u = load(PRE + "shared_expert.up_proj.weight").float()
d = load(PRE + "shared_expert.down_proj.weight").float()
sg = load(PRE + "shared_expert_gate.weight").float()
print("shared shapes:", tuple(g.shape), tuple(d.shape), tuple(sg.shape))
a = torch.nn.functional.silu(g @ x[0]) * (u @ x[0])
sh = torch.sigmoid(sg @ x[0]) * (d @ a)
mine = mine + sh.unsqueeze(0)
rel = float((mine - y).abs().max() / y.abs().max())
print(f"\n[{VAR}] 路由专家部分 rel={rel:.3e}")
print(f"mine[0,:4]={mine[0,:4].tolist()}")
print(f"y[0,:4]   ={y[0,:4].tolist()}")
print(f"|y| max={float(y.abs().max()):.4f}  |mine| max={float(mine.abs().max()):.4f}")
