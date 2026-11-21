"""用 sorted_token_ids 反查 cache1 行归属，再判定 gate/up 半区。"""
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
    m = re.search(r"fem_(\d+)_(\d+)\.pt$", f)
    if m:
        cands.setdefault(int(m.group(2)), f)
print("计数器 -> 文件（前 4）:", {k: os.path.basename(v) for k, v in sorted(cands.items())[:4]})
mid = torch.load(cands[min(cands)])
print("dump 键:", list(mid.keys()))
if "sorted_token_ids" not in mid:
    print("✗ 这个 dump 是旧格式（没有 sorted_token_ids），需要新请求"); raise SystemExit(0)

cache1 = mid["cache1"].float()
st = mid["sorted_token_ids"].long()
nt, tk = mid["num_tokens"], mid["topk"]
npost = mid["num_post"]
print(f"cache1 {tuple(cache1.shape)}  num_tokens={nt} topk={tk} num_post={npost}")
print("sorted_token_ids 前 12:", st[:12].tolist())

# 找属于 token 0 的两行（槽 0 和槽 1）
rows = [i for i in range(min(npost, st.numel())) if st[i].item() // tk == 0]
print("属于 token 0 的槽位行:", rows[:4], "对应的原始槽号:", [int(st[i]) for i in rows[:4]])
if not rows:
    print("✗ 没找到 token 0"); raise SystemExit(0)

_xd = torch.load(sorted(glob.glob(f"{P}/moe_x_*.pt"))[-1])
x = (_xd if torch.is_tensor(_xd) else _xd["x"]).float()
print("moe_x", tuple(x.shape))

from sglang.srt.layers.quantization.mxfp4 import _dequant_mxfp4_to_bf16  # noqa: E402

wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
_H = {}


def load(n):
    fn = os.path.join(M, wm[n])
    if fn not in _H:
        _H[fn] = safe_open(fn, framework="pt", device="cpu")
    return _H[fn].get_tensor(n)


row = rows[0]
got = cache1[row]
I = got.numel() // 2
xr = x[0].to("musa").float()
print(f"用行 {row}（原始槽 {int(st[row])}，I={I}）")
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
                 e,
                 float((got[:I] - g).abs().max()), float((got[:I] - u).abs().max()),
                 float((got[I:] - g).abs().max()), float((got[I:] - u).abs().max())))
best.sort()
for r in best[:4]:
    print("  %.3e e=%3d 前半~g=%.3e 前半~u=%.3e 后半~g=%.3e 后半~u=%.3e" % r)
