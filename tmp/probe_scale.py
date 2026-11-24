"""打印真模型里 fp4 专家权重的 dtype/shape 与 scale 容器形态（只读 header，不加载权重）。"""
import json
import os
import struct
import sys

MODEL = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
idx_path = os.path.join(MODEL, "model.safetensors.index.json")
idx = json.load(open(idx_path))["weight_map"]

pat = sys.argv[1] if len(sys.argv) > 1 else "layers.3.mlp.experts"
keys = [k for k in idx if pat in k]
print(f"匹配 {len(keys)} 个张量（{pat}）")
for k in sorted(keys)[:12]:
    print("  ", k, "->", idx[k])

want = {}
for k in keys:
    if ".experts.0." in k or ".experts.1." in k:
        want[k] = idx[k]
    elif "layers.6.ffn.experts" not in k and k.endswith((".w1.weight", ".w2.weight", ".w3.weight",
                                                       ".w1.scale", ".w2.scale", ".w3.scale")):
        want[k] = idx[k]

# 每个文件只读 header
seen = {}
for k, fn in want.items():
    p = os.path.join(MODEL, fn)
    if fn in seen:
        hdr = seen[fn]
    else:
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        seen[fn] = hdr
    ent = hdr.get(k)
    if ent is None:
        continue
    print(f"{k}\n    dtype={ent['dtype']} shape={ent['shape']} "
          f"bytes={ent['data_offsets'][1]-ent['data_offsets'][0]}")