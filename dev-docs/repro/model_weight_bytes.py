#!/usr/bin/env python3
"""算清"一次 decode step 必须从 HBM 读多少字节"——decode 的理论下限。

方法：读 safetensors 的 header（不加载权重），按名字分类累加字节数。
- 线性注意力层（36 层）/ 全注意力层（12 层）分别采样一层；
- MoE 专家按 topk 计（bs=1 时只有 topk 个专家被读），并考虑 TP=2 的专家分片；
- 常驻权重（embed / lm_head / hyper-connection）每步都要读。

用法：python model_weight_bytes.py <model_dir>
"""
import json
import sys
from collections import defaultdict

from safetensors import safe_open

M = sys.argv[1]
idx = json.load(open(f"{M}/model.safetensors.index.json"))["weight_map"]

DT = {"F8_E4M3": 1, "F8_E5M2": 1, "BF16": 2, "F16": 2, "F32": 4, "I8": 1, "U8": 1, "I32": 4, "I64": 8}


def tensor_bytes(name):
    f = f"{M}/{idx[name]}"
    with safe_open(f, framework="pt") as fh:
        sl = fh.get_slice(name)
        shape = sl.get_shape()
    # dtype 从 header 的 __metadata__/dtype 拿：safe_open 的 get_slice 不带 dtype，用键名推断
    n = 1
    for d in shape:
        n *= d
    # 量化权重：scale 是 fp32；experts/投影的 *.weight 是 fp8 或 mxfp4（打包后 0.5B/参数）
    if name.endswith("_scale_inv") or name.endswith("_scale"):
        return n * 4
    if name.endswith(".weight") and "experts" in name:
        return n // 2          # MXFP4：2 个参数/字节
    if name.endswith(".weight") and any(
        k in name for k in ("in_proj", "out_proj", "q_proj", "kv_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    ):
        return n * 1           # FP8
    return n * 2               # bf16


def bucket(name):
    if "experts" in name and "_scale" not in name:
        return "moe_experts"
    if "experts" in name:
        return "moe_expert_scales"
    if "hyper_connection" in name:
        return "hyper_connection"
    if "linear_attn" in name:
        if "_scale" in name:
            return "linear_attn_scales"
        return "linear_attn"
    if "self_attn" in name or "qsa" in name or "indexer" in name:
        return "full_attn" + ("_scales" if "_scale" in name else "")
    if "mlp" in name:
        return "mlp_shared" + ("_scales" if "_scale" in name else "")
    if "norm" in name or "A_log" in name or "dt_bias" in name or "conv1d" in name:
        return "small"
    return "other"


def layer_bytes(layer_idx):
    tot = defaultdict(int)
    pre = f"model.language_model.layers.{layer_idx}."
    for n in idx:
        if n.startswith(pre):
            tot[bucket(n[len(pre):])] += tensor_bytes(n)
    return tot


def main():
    glob_b = defaultdict(int)
    for n in idx:
        if not n.startswith("model.language_model.layers."):
            glob_b[bucket(n)] += tensor_bytes(n)

    l0 = layer_bytes(0)   # linear_attention
    l3 = layer_bytes(3)   # full_attention（full_attention_interval=4）
    print("=== 单层字节（线性注意力层, 层0）===")
    for k, v in sorted(l0.items(), key=lambda x: -x[1]):
        print(f"  {k:22s} {v/1e6:9.2f} MB")
    print(f"  {'合计':22s} {sum(l0.values())/1e6:9.2f} MB")
    print("=== 单层字节（全注意力层, 层3）===")
    for k, v in sorted(l3.items(), key=lambda x: -x[1]):
        print(f"  {k:22s} {v/1e6:9.2f} MB")
    print(f"  {'合计':22s} {sum(l3.values())/1e6:9.2f} MB")

    print("=== 全局权重 ===")
    for k, v in sorted(glob_b.items(), key=lambda x: -x[1]):
        print(f"  {k:22s} {v/1e6:9.2f} MB")

    exp = l0.get("moe_experts", 0) + l0.get("moe_expert_scales", 0)
    topk, E = 10, 512
    frac = topk / E
    per_layer_dense = sum(l0.values()) - exp
    per_layer_full_dense = sum(l3.values()) - (l3.get("moe_experts", 0) + l3.get("moe_expert_scales", 0))
    moe_all = 36 * exp + 12 * (l3.get("moe_experts", 0) + l3.get("moe_expert_scales", 0))
    dense_all = 36 * per_layer_dense + 12 * per_layer_full_dense
    g = sum(glob_b.values())

    print("=== decode 一步的 HBM 读取量（bs=1, TP=2）===")
    print(f"  权重总量（全部）           { (g+moe_all+dense_all)/1e9:8.2f} GB")
    print(f"  其中 MoE 专家              { moe_all/1e9:8.2f} GB")
    print(f"  其中 稠密（层内）          { dense_all/1e9:8.2f} GB")
    print(f"  其中 全局（embed/lm_head）  { g/1e9:8.2f} GB")
    need = dense_all + moe_all * frac + g
    print(f"  ⇒ 单卡（TP=2 后一半）      { need/2/1e9:8.2f} GB")
    for bw in (1300, 1600):
        ms = need / 2 / (bw * 1e9) * 1e3
        print(f"     HBM {bw} GB/s ⇒ {ms:6.2f} ms/step ⇒ {1000/ms:7.1f} tok/s")


if __name__ == "__main__":
    main()
