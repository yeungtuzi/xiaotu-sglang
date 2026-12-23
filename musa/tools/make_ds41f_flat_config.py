"""把 ds41f 的 multimodal 包装 config（text_config 嵌套）摊平成 fork 能吃的 DeepSeekV4Config。

- 权重/分词器文件用符号链接（不复制 475 GiB）
- 只保留 DeepSeekV4Config 认识的字段；不认识的（engram_*/dspark_*/candidate_*）另存 ds41f_extra.json
"""
import dataclasses, json, os, sys

SRC = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
DST = "/h/ds41f-flat"

sys.path.insert(0, "/h/sgl-musa-0516/python")
from sglang.srt.configs.deepseek_v4 import DeepSeekV4Config  # noqa: E402

raw = json.load(open(os.path.join(SRC, "config.json")))
tc = raw.get("text_config", {})
flat = dict(tc)

# 顶层字段与 text_config 合并（顶层优先的只有 quantization_config）
for k in ("quantization_config", "torch_dtype", "dtype"):
    if k in raw:
        flat[k] = raw[k]

known = {f.name for f in dataclasses.fields(DeepSeekV4Config)}
extra = {}
kept = dict(flat)   # 全量保留：加载走的是 transformers 的 _DeepseekV4ConfigAlias（接受任意字段）


# ---- 用真实张量形状校正默认值（读 safetensors header 得到）----
OVERRIDES = {
    "q_lora_rank": 1280,      # layers.0.attn.wq_a.weight = [1280, 5120]
    "o_lora_rank": 8192,      # layers.0.attn.wo_b.weight = [5120, 8192]
    "index_n_heads": 32,      # config: index_n_heads=32（默认 64）
    "index_head_dim": 128,
    "kv_lora_rank": 512,      # layers.0.attn.wkv.weight = [512, 5120]
    "v_head_dim": 512,        # head_dim 512 = 448 nope + 64 rope
    "qk_nope_head_dim": 448,
    "qk_rope_head_dim": 64,
    "window_size": 128,       # sliding_window=128
}
kept.update(OVERRIDES)
extra.pop("head_dim", None)

# 这些是 fork 里 is_deepseek_v4 / EntryClass 认的名字
kept["model_type"] = "deepseek_v4"
kept["architectures"] = ["DeepseekV4ForCausalLM"]

os.makedirs(DST, exist_ok=True)
for name in os.listdir(SRC):
    if name in ("config.json", "configuration.json"):
        continue
    src, dst = os.path.join(SRC, name), os.path.join(DST, name)
    if not os.path.lexists(dst):
        os.symlink(src, dst)

json.dump(kept, open(os.path.join(DST, "config.json"), "w"), indent=2, ensure_ascii=False)
json.dump(extra, open(os.path.join(DST, "ds41f_extra.json"), "w"), indent=2, ensure_ascii=False)

print("flat config 写入:", DST)
print("保留字段:", len(kept), " 剔除字段:", len(extra))
print("剔除的键:", sorted(extra.keys()))
print("关键值: layers=%s hidden=%s heads=%s experts=%s vocab=%s" % (
    kept.get("num_hidden_layers"), kept.get("hidden_size"), kept.get("num_attention_heads"),
    kept.get("n_routed_experts"), kept.get("vocab_size")))
