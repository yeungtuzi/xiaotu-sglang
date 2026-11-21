"""用真实权重在 torch 里重算 layer0 GDN，与生产输出逐位置对比。"""
import json
import os

import torch

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
P = "/home/mccuseradmin/s5000/probe"
PRE = "model.language_model.layers.0.linear_attn."
from safetensors import safe_open  # noqa: E402

wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
_H = {}
torch.set_grad_enabled(False)


def load(name):
    fn = os.path.join(M, wm[name])
    if fn not in _H:
        _H[fn] = safe_open(fn, framework="pt", device="cpu")
    return _H[fn].get_tensor(name)


def deq_block(w, s):
    """block-FP8: w [N,K] e4m3, s [N/128, K/128] → [N,K] fp32"""
    n, k = w.shape
    sf = s.float().repeat_interleave(128, 0).repeat_interleave(128, 1)[:n, :k]
    return w.float() * sf


x = torch.load(f"{P}/gdn_dump.pt")["x"].float()      # [T,2560]
y = torch.load(f"{P}/gdn_dump_out.pt")["y"].float()
T = x.shape[0]
print("T =", T)

w_qkv = deq_block(load(PRE + "in_proj_qkv.weight"), load(PRE + "in_proj_qkv.weight_scale_inv"))
w_z = deq_block(load(PRE + "in_proj_z.weight"), load(PRE + "in_proj_z.weight_scale_inv"))
w_o = deq_block(load(PRE + "out_proj.weight"), load(PRE + "out_proj.weight_scale_inv"))
A_log = load(PRE + "A_log").float()
dt_bias = load(PRE + "dt_bias").float()
w_conv = load(PRE + "conv1d.weight").float().squeeze(1)     # [10240,4]
norm_w = load(PRE + "norm.weight").float()                  # [128]
w_a = load(PRE + "in_proj_a.weight").float()
w_b = load(PRE + "in_proj_b.weight").float()

qkv = x @ w_qkv.T                                           # [T,10240]
# 因果 conv1d（核 4，左补 3）+ silu
pad = torch.zeros(T + 3, 10240)
pad[3:] = qkv
conv = torch.zeros(T, 10240)
for j in range(4):
    conv += pad[3 - j: 3 - j + T] * w_conv[:, j]
conv = torch.nn.functional.silu(conv)

q = conv[:, :2048].reshape(T, 16, 128)
k = conv[:, 2048:4096].reshape(T, 16, 128)
v = conv[:, 4096:].reshape(T, 48, 128)
z = (x @ w_z.T).reshape(T, 48, 128)
a = x @ w_a.T
b = x @ w_b.T
g = -A_log.exp()[None, :] * torch.nn.functional.softplus(a + dt_bias[None, :])
beta = torch.sigmoid(b)

q = torch.nn.functional.normalize(q, dim=-1) * (128 ** -0.5)
k = torch.nn.functional.normalize(k, dim=-1)

S = torch.zeros(48, 128, 128)
outs = []
for t in range(T):
    kk = k[t].repeat_interleave(3, dim=0)     # 16 -> 48
    qq = q[t].repeat_interleave(3, dim=0)
    S = S * g[t][:, None, None].exp()
    pred = torch.einsum("hk,hkv->hv", kk, S)
    S = S + beta[t][:, None, None] * kk[:, :, None] * (v[t] - pred)[:, None, :]
    outs.append(torch.einsum("hk,hkv->hv", qq, S))
o = torch.stack(outs)                          # [T,48,128]
o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * norm_w
o = o * torch.nn.functional.silu(z)
mine = o.reshape(T, 6144) @ w_o.T

err = (mine - y).abs().max(dim=-1).values / y.abs().max()
rel = float((mine - y).abs().max() / y.abs().max())
print(f"整体 rel = {rel:.3e}")
print("逐位置 rel（前 8 / 后 8）:")
print("  ", [round(float(e), 4) for e in err[:8]])
print("  ", [round(float(e), 4) for e in err[-8:]])
print(f"|y|max={float(y.abs().max()):.4f} |mine|max={float(mine.abs().max()):.4f}")
