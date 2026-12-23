"""统计稠密 vs MoE 的 FLOPs 占比（按 checkpoint 真实形状）。"""
import json
import re

import torch
from safetensors import safe_open

MD = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
idx = json.load(open(f"{MD}/model.safetensors.index.json"))["weight_map"]
keys = [k for k in idx if k.endswith(".weight") and ".layers." in k]

H = 2560
dense = {}
moe = 0.0
moe_keys = []
shapes = {}
by_shard = {}
for k, s in idx.items():
    by_shard.setdefault(s, []).append(k)

for shard, ks in by_shard.items():
    need = [k for k in ks if k.endswith(".weight") and ".layers." in k]
    if not need:
        continue
    with safe_open(f"{MD}/{shard}", framework="pt", device="cpu") as f:
        for k in need:
            if k not in f.keys():
                continue
            sh = f.get_slice(k).get_shape()
            if "experts" in k:
                moe_keys.append((k, sh))
                continue
            n = 1
            for d in sh[:-1]:
                n *= d
            nm = re.sub(r"layers\.\d+\.", "layers.N.", k)
            dense.setdefault(nm, (n, sh[-1]))

nlayers = 48
for nm, (n, k) in sorted(dense.items(), key=lambda x: -x[1][0]):
    print(f"  {nm}: {n}x{k} -> {2*n*k/1e6:.2f} MFLOP/token/layer", flush=True)

dense_fl = sum(2 * n * k for n, k in dense.values()) * nlayers
# MoE: 每层 w13 [640, 1280] + w2 [2560, 160]（TP=2 分片后的形状），按 10 expert/token
moe_fl = 0.0
for k, sh in moe_keys:
    if ".experts." in k and k.endswith("weight"):
        nn = 1
        for d in sh[:-1]:
            nn *= d
        moe_fl += 2 * nn * sh[-1]
print(f"\n每层稠密 FLOPs/token = {dense_fl/nlayers/1e6:.1f} MFLOP", flush=True)
print(f"MoE(单 rank, TP=2) FLOPs/token/layer = {moe_fl*10/1e6:.1f} MFLOP (x10 experts)", flush=True)
tot = dense_fl + moe_fl * 10 * 48
print(f"稠密占比 = {dense_fl/tot*100:.1f}%   MoE 占比 = {moe_fl*10*48/tot*100:.1f}%", flush=True)
print(f"若稠密 fp8 (1.80x) ⇒ prefill 加速 ≈ {1/(dense_fl/tot/1.80 + (1-dense_fl/tot)):.2f}x", flush=True)
