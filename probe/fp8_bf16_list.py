"""列出所有 BF16 的 2D GEMM 权重（非 MoE/PLE/embed）。"""
import json
from collections import defaultdict

from safetensors import safe_open

MD = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
idx = json.load(open(f"{MD}/model.safetensors.index.json"))["weight_map"]
by_shard = defaultdict(list)
for k, s in idx.items():
    by_shard[s].append(k)

rows = []
for shard, ks in by_shard.items():
    with safe_open(f"{MD}/{shard}", framework="pt", device="cpu") as f:
        have = set(f.keys())
        for k in ks:
            if k not in have:
                continue
            sl = f.get_slice(k)
            t = str(sl.get_dtype()).split(".")[-1]
            if t != "BF16" or sl.get_shape().__len__() != 2:
                continue
            if "experts" in k or ".ple." in k:
                continue
            sh = sl.get_shape()
            rows.append((k, sh[0] * sh[1] * 2, shard))
rows.sort(key=lambda x: -x[1])
print(f"BF16 2D 权重共 {len(rows)} 个，{sum(r[1] for r in rows)/2**30:.2f} GiB", flush=True)
import re
pat = defaultdict(float)
for k, b, _ in rows:
    nm = re.sub(r"\.\d+\.", ".N.", k)
    pat[nm] += b
for nm, b in sorted(pat.items(), key=lambda x: -x[1]):
    print(f"  {nm.split('language_model.')[-1][:70]:72s} {b/2**20:8.1f} MiB", flush=True)
