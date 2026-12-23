"""检查 embedding / lm_head 是否有零行/NaN 行（词表损坏区）。"""
import json
import os

import torch
from safetensors import safe_open

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
idx = json.load(open(os.path.join(M, "model.safetensors.index.json")))
wmap = idx["weight_map"]
targets = [k for k in wmap if ("embed_tokens" in k or "lm_head" in k) and k.endswith(".weight")]
print("目标张量:", targets[:6])

for name in targets[:4]:
    f = os.path.join(M, wmap[name])
    with safe_open(f, framework="pt", device="cpu") as fh:
        t = fh.get_tensor(name)
    tf = t.float()
    n = tf.shape[0]
    rown = tf.norm(dim=-1)
    zero = int((rown == 0).sum())
    nan = int(torch.isnan(tf).sum())
    print(f"\n{name}: shape={tuple(t.shape)} dtype={t.dtype}")
    print(f"  零行={zero}/{n}  NaN={nan}  norm: min={float(rown.min()):.4e} "
          f"median={float(rown.median()):.4e} max={float(rown.max()):.4e}")
    if zero:
        zs = torch.nonzero(rown == 0).flatten()
        print(f"  零行 id 范围: {int(zs.min())} .. {int(zs.max())} (示例 {zs[:8].tolist()})")
    del t, tf
