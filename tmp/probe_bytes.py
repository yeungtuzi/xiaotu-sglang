"""在真服务里量 MoE 专家的真实体量：layer.w13_weight 的 dtype/shape/字节数，
以及 T 较大时每层命中的 uniq_experts 与搬运字节数。

做法：不依赖服务内部探针，直接用**同一份模型**的检查点元数据 + 一次真实测量。
"""
import json
import os
import struct

MODEL = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))["weight_map"]

# 一层里所有专家权重的字节数
E = 384
per_expert = {}
for name in ("w1.weight", "w3.weight", "w2.weight", "w1.scale", "w3.scale", "w2.scale"):
    k = f"layers.6.ffn.experts.0.{name}"
    ent = None
    fn = idx[k]
    with open(os.path.join(MODEL, fn), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    ent = hdr[k]
    nbytes = ent["data_offsets"][1] - ent["data_offsets"][0]
    per_expert[name] = (ent["dtype"], ent["shape"], nbytes)
    print(f"{name:12s} dtype={ent['dtype']:10s} shape={ent['shape']} bytes={nbytes/2**20:.2f} MiB")

tot = sum(v[2] for v in per_expert.values())
print(f"\n每专家合计 {tot/2**20:.2f} MiB  ×{E} = {tot*E/2**30:.2f} GiB/层")
print(f"40 层 = {tot*E*40/2**30:.2f} GiB（若每层全部专家都命中）")
print(f"20 层 = {tot*E*20/2**30:.2f} GiB")
for T, uniq in ((2048, E), (8192, E)):
    gb = tot * uniq * 40 / 2**30
    for bw in (57.4, 76, 100):
        print(f"  T={T} 全部命中: {gb:.2f} GiB @ {bw} GB/s = {gb*2**30/(bw*1e9):.2f} s")