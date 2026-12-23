"""列出 layer 0/1 的稠密权重形状与 FLOPs。"""
import json
from collections import defaultdict

from safetensors import safe_open

MD = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
idx = json.load(open(f"{MD}/model.safetensors.index.json"))["weight_map"]
by_shard = defaultdict(list)
for k, s in idx.items():
    by_shard[s].append(k)

want = ("layers.0.", "layers.1.")
for shard, ks in by_shard.items():
    need = [k for k in ks if k.endswith(".weight") and any(w in k for w in want)]
    if not need:
        continue
    with safe_open(f"{MD}/{shard}", framework="pt", device="cpu") as f:
        have = set(f.keys())
        for k in sorted(need):
            if k not in have:
                continue
            sh = f.get_slice(k).get_shape()
            n = 1
            for d in sh[:-1]:
                n *= d
            fl = 2 * n * sh[-1]
            tag = "MOE" if "experts" in k else "   "
            if fl > 5e6 or tag == "MOE":
                print(f"  {tag} {k.split('layers.')[1][:60]:62s} {str(sh):22s} {fl/1e6:8.2f} MFLOP", flush=True)
