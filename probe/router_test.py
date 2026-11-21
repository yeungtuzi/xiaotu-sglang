"""路由 kernel vs torch 参考（真实 logits）。"""
import glob
import json
import os

import sys

sys.path.insert(0, '/home/mccuseradmin/s5000/sgl-musa-0516/python')
import torch
from safetensors import safe_open

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
P = "/home/mccuseradmin/s5000/probe"
wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
name = "model.language_model.layers.0.mlp.gate.weight"
with safe_open(os.path.join(M, wm[name]), framework="pt", device="cpu") as f:
    W = f.get_tensor(name).float()

yf = sorted(glob.glob(f"{P}/moe_y_*.pt"), key=os.path.getmtime)[-1]
x = torch.load(yf.replace("moe_y_", "moe_x_"))["x"].float()
x = x.musa()
W = W.musa()
logits = (x @ W.T)
print("logits", tuple(logits.shape))

from sglang.srt.layers.moe.topk import fused_topk_softmax_torch_raw_logits  # noqa: E402
from sglang.srt.layers.moe.qfnmx_router import qfnmx_topk  # noqa: E402

dev = logits.device
h = torch.zeros(logits.shape[0], 1, device=dev)
for renorm in (True, False):
    for name_k, fn in (("torch", fused_topk_softmax_torch_raw_logits), ("qfnmx", qfnmx_topk)):
        try:
            w, ids = fn(h, logits, 10, renorm)
            print(f"\nrenorm={renorm} {name_k}: ids[0]={ids[0].tolist()} w[0]={[round(float(v),4) for v in w[0]]}")
        except Exception as e:
            print(f"\nrenorm={renorm} {name_k} 失败: {e}")
# 直接比对
wt, it = fused_topk_softmax_torch_raw_logits(h, logits, 10, True)
wq, iq = qfnmx_topk(h, logits, 10, True)
same = int((it.sort(dim=-1).values == iq.sort(dim=-1).values).all(dim=-1).sum())
print(f"\n专家集合一致的行数: {same}/{logits.shape[0]}")
print(f"权重最大差: {float((wt - wq).abs().max()):.4e}")
