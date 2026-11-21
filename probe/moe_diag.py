"""分析 MoE 误差结构：缩放 vs 逐行错位。"""
import glob
import json
import os

import torch
from safetensors import safe_open

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
P = "/home/mccuseradmin/s5000/probe"
PRE = "model.language_model.layers.0.mlp."
wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
_H = {}
torch.set_grad_enabled(False)


def load(name):
    fn = os.path.join(M, wm[name])
    if fn not in _H:
        _H[fn] = safe_open(fn, framework="pt", device="cpu")
    return _H[fn].get_tensor(name)


FP4 = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])


def deq(w, s):
    lo = (w & 0x0F).long()
    hi = ((w >> 4) & 0x0F).long()
    v = torch.empty(w.shape[:-1] + (w.shape[-1] * 2,), dtype=torch.float32)
    v[..., 0::2] = FP4[lo & 0x7] * torch.where(lo >= 8, -1.0, 1.0)
    v[..., 1::2] = FP4[hi & 0x7] * torch.where(hi >= 8, -1.0, 1.0)
    return v * torch.pow(2.0, s.float() - 127.0).repeat_interleave(32, dim=-1)


yf = sorted(glob.glob(f"{P}/moe_y_*.pt"), key=os.path.getmtime)[-1]
x = torch.load(yf.replace("moe_y_", "moe_x_"))["x"].float()
y = torch.load(yf)["y"].float()
T = min(6, x.shape[0])
router = load(PRE + "gate.weight").float()
logits = x[:T] @ router.T
tw, ti = torch.topk(logits, 10, dim=-1)
import os as _o
VAR = _o.environ.get("W2", "rawlogits")
if VAR == "rawlogits":
    w_raw = tw
elif VAR == "renorm":
    w_raw = torch.softmax(tw, -1)
else:
    w_raw = torch.gather(torch.softmax(logits, -1), 1, ti)
print("weight variant:", VAR)

g = load(PRE + "shared_expert.gate_proj.weight").float()
u = load(PRE + "shared_expert.up_proj.weight").float()
d = load(PRE + "shared_expert.down_proj.weight").float()
sg = load(PRE + "shared_expert_gate.weight").float()

print(f"分析 {T} 行，dump={os.path.basename(yf)}")
for t in range(T):
    acc = torch.zeros(2560)
    for j in range(10):
        e = int(ti[t, j])
        gg = deq(load(PRE + f"experts.{e}.gate_proj.weight"), load(PRE + f"experts.{e}.gate_proj.weight_scale"))
        uu = deq(load(PRE + f"experts.{e}.up_proj.weight"), load(PRE + f"experts.{e}.up_proj.weight_scale"))
        dd = deq(load(PRE + f"experts.{e}.down_proj.weight"), load(PRE + f"experts.{e}.down_proj.weight_scale"))
        act = torch.nn.functional.silu(gg @ x[t]) * (uu @ x[t])
        acc += float(w_raw[t, j]) * (dd @ act)
    sh = torch.sigmoid(sg @ x[t]) * (d @ (torch.nn.functional.silu(g @ x[t]) * (u @ x[t])))
    mine = acc + sh
    yy = y[t]
    k = float((yy @ mine) / (mine @ mine + 1e-9))
    res = float((yy - k * mine).abs().max() / yy.abs().max())
    raw = float((yy - mine).abs().max() / yy.abs().max())
    print(f"  row{t:2d} rel={raw:.4f} (缩放后={res:.4f})")
