"""查看 checkpoint 中 gate / shared_expert / embed 的存储 dtype。"""
import glob
import json
import os
import struct

D = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
idx = os.path.join(D, "model.safetensors.index.json")
want = ["mlp.gate.weight", "shared_expert.gate_up_proj", "embed_tokens.weight", "layers.0.ple"]
found = {}
if os.path.isfile(idx):
    m = json.load(open(idx))["weight_map"]
    files = {}
    for k, v in m.items():
        if any(w in k for w in want) and k.startswith("model.language_model.layers.0") or k.endswith("embed_tokens.weight"):
            files.setdefault(v, []).append(k)
    for f, keys in list(files.items())[:3]:
        p = os.path.join(D, f)
        with open(p, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k in keys[:6]:
            info = hdr.get(k)
            if info:
                found[k] = (info.get("dtype"), info.get("shape"))
for k, v in list(found.items())[:10]:
    print(k, v)
print("total matched:", len(found))
