"""准确统计：稠密 vs MoE FLOPs（per token）。"""
import json
import re
from collections import defaultdict

from safetensors import safe_open

MD = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
idx = json.load(open(f"{MD}/model.safetensors.index.json"))["weight_map"]
by_shard = defaultdict(list)
for k, s in idx.items():
    by_shard[s].append(k)

per_layer = defaultdict(float)
moe_shapes = []
for shard, ks in by_shard.items():
    need = [k for k in ks if k.endswith(".weight") and ".layers." in k]
    if not need:
        continue
    with safe_open(f"{MD}/{shard}", framework="pt", device="cpu") as f:
        have = set(f.keys())
        for k in need:
            if k not in have:
                continue
            sh = f.get_slice(k).get_shape()
            m = re.search(r"layers\.(\d+)\.", k)
            if not m:
                continue
            if "experts" in k:
                moe_shapes.append((k, sh))
                continue
            n = 1
            for d in sh[:-1]:
                n *= d
            per_layer[int(m.group(1))] += 2 * n * sh[-1]

nlayer = len(per_layer)
dense_total = sum(per_layer.values())
print(f"层数={nlayer}  稠密 FLOPs/token = {dense_total/1e6:.0f} MFLOP "
      f"(均值 {dense_total/nlayer/1e6:.1f} MFLOP/层)", flush=True)

# MoE：每层一个专家权重形状（含 512 experts 维）
sh = moe_shapes[0][1] if moe_shapes else None
print("MoE 权重形状样例:", [s for k, s in moe_shapes[:3]], flush=True)
w13 = w2 = None
for k, s in moe_shapes:
    if "w13" in k or s[1] == 640:
        w13 = s
    elif "w2" in k or s[1] == 2560:
        w2 = s
E_ = w13[0] if w13 else 512
topk = 10
f13 = 2 * w13[1] * w13[2]
f2 = 2 * w2[1] * w2[2]
moe_pt = topk * (f13 + f2)
print(f"MoE/层/token = {moe_pt/1e6:.1f} MFLOP  (w13 {w13}, w2 {w2}, topk={topk})", flush=True)
moe_total = moe_pt * nlayer
tot = dense_total + moe_total
print(f"稠密占比 = {dense_total/tot*100:.1f}%   MoE 占比 = {moe_total/tot*100:.1f}%", flush=True)
print(f"若稠密 fp8(1.80x) ⇒ prefill 加速 ≈ {1/(dense_total/tot/1.80 + moe_total/tot):.2f}x", flush=True)
