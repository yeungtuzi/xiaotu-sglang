"""统计非 MoE 权重总字节数 + 磁盘余量，决定能否全量转 fp8。"""
import json
import os
import shutil
from collections import defaultdict

from safetensors import safe_open

MD = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
idx = json.load(open(f"{MD}/model.safetensors.index.json"))["weight_map"]
by_shard = defaultdict(list)
for k, s in idx.items():
    by_shard[s].append(k)

DT = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "I32": 4, "I64": 8, "BOOL": 1}
tot = defaultdict(float)
per_dtype = defaultdict(float)
for shard, ks in by_shard.items():
    with safe_open(f"{MD}/{shard}", framework="pt", device="cpu") as f:
        have = set(f.keys())
        for k in ks:
            if k not in have:
                continue
            sl = f.get_slice(k)
            sh = sl.get_shape()
            n = 1
            for d in sh:
                n *= d
            t = str(sl.get_dtype()).split(".")[-1]
            b = n * DT.get(t, 2)
            key = "MoE" if "experts" in k else ("PLE" if ".ple." in k else
                  ("embed" if "embed_tokens" in k else ("lm_head" if "lm_head" in k else "dense")))
            tot[key] += b
            per_dtype[(key, t)] += b

print("按类别（GiB）:", flush=True)
for k, v in sorted(tot.items(), key=lambda x: -x[1]):
    print(f"  {k:8s} {v/2**30:8.2f} GiB", flush=True)
print("按 (类别,dtype)（GiB）:", flush=True)
for (k, t), v in sorted(per_dtype.items(), key=lambda x: -x[1])[:8]:
    print(f"  {k:8s} {t:9s} {v/2**30:8.2f}", flush=True)
print(f"\n合计 {sum(tot.values())/2**30:.2f} GiB", flush=True)

st = shutil.disk_usage("/data")
print(f"/data 总量 {st.total/2**30:.0f} GiB, 已用 {st.used/2**30:.0f}, 可用 {st.free/2**30:.0f} GiB", flush=True)
st2 = shutil.disk_usage("/")
print(f"/     可用 {st2.free/2**30:.0f} GiB", flush=True)
non_moe = sum(v for k, v in tot.items() if k != "MoE")
print(f"非 MoE 转 fp8 后预计 {non_moe/2**30/2:.2f} GiB（原 {non_moe/2**30:.2f}）", flush=True)
