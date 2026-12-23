"""对 cache1 的槽 0 遍历全部专家，判定半区归属（gate/up）。"""
import glob
import json
import os
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

P = "/home/mccuseradmin/s5000/probe"
M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
_xd = torch.load(sorted(glob.glob(f"{P}/moe_x_*.pt"))[-1])
if isinstance(_xd, dict):
    print("moe_x 字典键:", {k: (tuple(v.shape) if torch.is_tensor(v) else type(v).__name__)
                            for k, v in _xd.items()})
    _key = "x" if "x" in _xd else [k for k, v in _xd.items() if torch.is_tensor(v) and v.dim() == 2][0]
    print("使用键:", _key)
    _xd = _xd[_key]
x = _xd.float()
import re
_cands = {}
for f in glob.glob(f"{P}/fem_*.pt"):
    m = re.search(r"fem_(\d+)_(\d+)\.pt$", f)
    if m:
        _cands.setdefault(int(m.group(2)), f)
print("计数器 -> 文件（前 6 个）:", {k: os.path.basename(v) for k, v in sorted(_cands.items())[:6]})
mid = torch.load(_cands[1])   # 计数器 1 = layer 0
c1 = mid["cache1"].float()
nt, tk = mid["num_tokens"], mid["topk"]
print("x", tuple(x.shape), "cache1", tuple(c1.shape), "nt", nt, "topk", tk)

from sglang.srt.layers.quantization.mxfp4 import _dequant_mxfp4_to_bf16  # noqa: E402

wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
_H = {}


def load(n):
    fn = os.path.join(M, wm[n])
    if fn not in _H:
        _H[fn] = safe_open(fn, framework="pt", device="cpu")
    return _H[fn].get_tensor(n)


slot = 0                    # 第 0 个 token 的第 0 个 topk 槽
got = c1[slot]
I = got.numel() // 2
xr = x[0].to("musa").float()
print("I =", I)

best = []
for e in range(0, 512, 1):
    PRE = f"model.language_model.layers.0.mlp.experts.{e}."
    Wg = _dequant_mxfp4_to_bf16(load(PRE + "gate_proj.weight").to("musa"),
                                load(PRE + "gate_proj.weight_scale").to("musa")).float()
    Wu = _dequant_mxfp4_to_bf16(load(PRE + "up_proj.weight").to("musa"),
                                load(PRE + "up_proj.weight_scale").to("musa")).float()
    g = (xr @ Wg.T)[:I].cpu()
    u = (xr @ Wu.T)[:I].cpu()
    dg0 = float((got[:I] - g).abs().max())
    du0 = float((got[:I] - u).abs().max())
    dg1 = float((got[I:] - g).abs().max())
    du1 = float((got[I:] - u).abs().max())
    best.append((min(dg0, du0, dg1, du1), e, dg0, du0, dg1, du1))
    if e % 128 == 0:
        print(f"  ...已测 {e} 个专家")
best.sort()
print("最匹配的 5 个专家（差, e, 前半~gate, 前半~up, 后半~gate, 后半~up）：")
for row in best[:5]:
    print("  %.3e  e=%3d  g0=%.3e u0=%.3e g1=%.3e u1=%.3e" % row)
