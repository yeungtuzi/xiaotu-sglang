"""用真实 dump 判定 cache1 前后两半各是 gate 还是 up。"""
import glob
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

D = "/home/mccuseradmin/s5000/probe/dumps"
M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"

xs = sorted(glob.glob(f"{D}/moe_x_*.pt"))
mids = sorted(glob.glob(f"{D}/fem_mid_*.pt"))
idxs = sorted(glob.glob(f"{D}/idx_*.pt"))
print("moe_x:", [os.path.basename(p) for p in xs])
print("fem_mid:", [os.path.basename(p) for p in mids][:3], "...")
print("idx:", [os.path.basename(p) for p in idxs][:3], "...")
if not xs or not mids or not idxs:
    print("缺 dump"); raise SystemExit(0)

x = torch.load(xs[-1]).float()
c1 = torch.load(mids[-1]).float()
topk = torch.load(idxs[-1])
print("x", tuple(x.shape), "cache1", tuple(c1.shape))
print("topk", tuple(topk.shape), "前 3 行:", topk[:3].tolist()[:1] if topk.dim() > 1 else topk[:6].tolist())

I = c1.shape[1] // 2
print("I =", I)

wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
_H = {}


def load(n):
    fn = os.path.join(M, wm[n])
    if fn not in _H:
        _H[fn] = safe_open(fn, framework="pt", device="cpu")
    return _H[fn].get_tensor(n)


from sglang.srt.layers.quantization.mxfp4 import _dequant_mxfp4_to_bf16  # noqa: E402

e = 0
PRE = f"model.language_model.layers.0.mlp.experts.{e}."
Wg = _dequant_mxfp4_to_bf16(load(PRE + "gate_proj.weight").to("musa"),
                            load(PRE + "gate_proj.weight_scale").to("musa")).float().cpu()
Wu = _dequant_mxfp4_to_bf16(load(PRE + "up_proj.weight").to("musa"),
                            load(PRE + "up_proj.weight_scale").to("musa")).float().cpu()

for tok in (0, 1):
    xr = x[tok].to("musa").float()
    g = (xr @ Wg.T.to("musa")).cpu()
    u = (xr @ Wu.T.to("musa")).cpu()
    print(f"token {tok}: |gate|max={float(g.abs().max()):.4e} |up|max={float(u.abs().max()):.4e}")
    for half, name in ((0, "前半"), (1, "后半")):
        got = c1[tok * 10 + 0][half * I:(half + 1) * I]   # 第 0 个 topk 槽
        for label, ref in (("gate", g), ("up", u)):
            n = min(I, ref.numel())
            d = float((got[:n] - ref[:n]).abs().max())
            rel = d / max(float(ref[:n].abs().max()), 1e-12)
            print(f"   {name} vs {label}: 差={d:.4e} 相对={rel:.1%}")
