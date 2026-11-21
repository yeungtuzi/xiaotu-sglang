"""扫描 layer0 全部专家的 MXFP4 尺度是否异常（0/255）。"""
import json
import os

import torch
from safetensors import safe_open

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
PRE = "model.language_model.layers.0.mlp.experts."
_H = {}
bad = []
stats = []
for e in range(512):
    for proj in ("gate_proj", "up_proj", "down_proj"):
        name = f"{PRE}{e}.{proj}.weight_scale"
        fn = os.path.join(M, wm[name])
        if fn not in _H:
            _H[fn] = safe_open(fn, framework="pt", device="cpu")
        t = _H[fn].get_tensor(name)
        z = int((t == 0).sum())
        mx = int((t == 255).sum())
        hi = int((t > 200).sum())
        mean = float(t.float().mean())
        if z or mx or hi:
            bad.append((e, proj, z, mx, hi, round(mean, 2)))
        stats.append((e, proj, mean))
print(f"专家数=512 检查张量={len(stats)}")
print(f"异常张量数（含 0 或 255 或 >200 的 scale）={len(bad)}")
for b in bad[:12]:
    print("  expert=%d %s zeros=%d max255=%d >200=%d mean=%.1f" % b)
allm = [s[2] for s in stats]
print(f"scale 均值分布: min={min(allm):.1f} max={max(allm):.1f} mean={sum(allm)/len(allm):.1f}")
