"""真实专家权重形状/布局检查。"""
import json
import os
import struct

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
idx = json.load(open(os.path.join(M, "model.safetensors.index.json")))
wm = idx["weight_map"]
keys = [k for k in wm if ("layers.0." in k and "experts" in k and ("w13" in k or "w2" in k))]
for k in sorted(keys)[:8]:
    print(f"{k:70s} -> {wm[k]}")
# 从 safetensors header 读形状
def shapes(fname, want):
    p = os.path.join(M, fname)
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return {k: (v["shape"], v["dtype"]) for k, v in hdr.items() if k in want}

seen = set()
for k in sorted(keys):
    f = wm[k]
    if f in seen:
        continue
    seen.add(f)
    for kk, vv in shapes(f, set(keys)) if False else []:
        pass
# 一次性把 layer0 的所有目标张量按文件聚合
by_file = {}
for k in keys:
    by_file.setdefault(wm[k], []).append(k)
for f, ks in by_file.items():
    got = shapes(f, set(ks))
    for k in sorted(got):
        print(f"  {k:66s} shape={got[k][0]} dtype={got[k][1]}")
