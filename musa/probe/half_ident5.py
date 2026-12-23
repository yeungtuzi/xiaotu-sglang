"""按计数器把 fe_*（含 hidden）与 fem_*_1（含 cache1+sorted_ids）配对后判定半区。"""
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

def idx(pat, grp=1):
    d = {}
    for f in glob.glob(f"{P}/{pat}"):
        m = re.search(r"_(\d+)\.pt$", f)
        if m:
            d[int(m.group(1))] = f
    return d

fes = idx("fe_*.pt")
fems = idx("fem_*.pt")
both = sorted(set(fes) & set(fems))
print("fe 计数:", len(fes), " fem 计数:", len(fems), " 交集:", len(both))
if not both:
    print("✗ 无共同计数器"); raise SystemExit(0)
c = both[0]
fe = torch.load(fes[c]); fm = torch.load(fems[c])
print(f"用计数器 {c}: fe 键={list(fe.keys())} fem 键={list(fm.keys())}")
if "sorted_token_ids" not in fm:
    print("✗ fem 是旧格式"); raise SystemExit(0)

hid = fe.get("hidden", fe.get("hidden_states"))
if not torch.is_tensor(hid):
    hid = next(v for v in fe.values() if torch.is_tensor(v) and v.dim() == 2)
hid = hid.float()
c1 = fm["cache1"].float()
st = fm["sorted_token_ids"].long()
nt, tk = fm["num_tokens"], fm["topk"]
npost = fm["num_post"]
print(f"hidden {tuple(hid.shape)}  cache1 {tuple(c1.shape)}  nt={nt} tk={tk} npost={npost}")
rows = [i for i in range(min(npost, st.numel())) if st[i].item() // tk == 0]
print("token 0 的行:", rows[:4], "原始槽:", [int(st[i]) for i in rows[:4]])
if not rows:
    print("✗ 无 token 0"); raise SystemExit(0)

from sglang.srt.layers.quantization.mxfp4 import _dequant_mxfp4_to_bf16  # noqa: E402

wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
_H = {}


def load(n):
    fn = os.path.join(M, wm[n])
    if fn not in _H:
        _H[fn] = safe_open(fn, framework="pt", device="cpu")
    return _H[fn].get_tensor(n)


row = rows[0]
got = c1[row]
I = got.numel() // 2
xr = hid[0].to("musa").float()
print(f"用行 {row}（I={I}）")
best = []
for e in range(512):
    PRE = f"model.language_model.layers.0.mlp.experts.{e}."
    Wg = _dequant_mxfp4_to_bf16(load(PRE + "gate_proj.weight").to("musa"),
                                load(PRE + "gate_proj.weight_scale").to("musa")).float()
    Wu = _dequant_mxfp4_to_bf16(load(PRE + "up_proj.weight").to("musa"),
                                load(PRE + "up_proj.weight_scale").to("musa")).float()
    g = (xr @ Wg.T)[:I].cpu()
    u = (xr @ Wu.T)[:I].cpu()
    best.append((min(float((got[:I] - g).abs().max()), float((got[:I] - u).abs().max()),
                     float((got[I:] - g).abs().max()), float((got[I:] - u).abs().max())),
                 e, float((got[:I] - g).abs().max()), float((got[:I] - u).abs().max()),
                 float((got[I:] - g).abs().max()), float((got[I:] - u).abs().max())))
best.sort()
for r in best[:4]:
    print("  %.3e e=%3d 前半~g=%.3e 前半~u=%.3e 后半~g=%.3e 后半~u=%.3e" % r)
