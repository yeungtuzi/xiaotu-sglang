"""生成 ds41f 的"裁剪模型目录"：只保留前 N 层（默认 2），其余文件用符号链接。

用途：在不加载 475 GiB 的情况下验证真实权重加载路径（fp4 专家解包、Engram 表 mmap、load_weights 键映射）。
"""
import json, os, sys

SRC = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
DST = f"/h/ds41f-{N}l"

raw = json.load(open(os.path.join(SRC, "config.json")))
tc = raw["text_config"]
tc["num_hidden_layers"] = N
tc["compress_ratios"] = (tc["compress_ratios"] + [0] * 8)[: N + 3]
tc["engram_layer_ids"] = [i for i in tc.get("engram_layer_ids", []) if i < N] or [1]
tc["kv_source_layer_ids"] = [i for i in tc.get("kv_source_layer_ids", []) if i < N]
tc["index_source_layer_ids"] = [i for i in tc.get("index_source_layer_ids", []) if i < N]
tc["num_nextn_predict_layers"] = 1
if "dspark_target_layer_ids" in tc:
    tc["dspark_target_layer_ids"] = [i for i in tc["dspark_target_layer_ids"] if i < N] or [N - 1]
raw["text_config"] = tc

os.makedirs(DST, exist_ok=True)
for name in os.listdir(SRC):
    if name == "config.json":
        continue
    src, dst = os.path.join(SRC, name), os.path.join(DST, name)
    if os.path.islink(dst) or os.path.exists(dst):
        continue
    os.symlink(src, dst)
json.dump(raw, open(os.path.join(DST, "config.json"), "w"), indent=2, ensure_ascii=False)

# 只保留被引用到的那几个 shard 的"必要"权重：不改 index，让加载器自己跳过不存在层
print("裁剪目录:", DST, " 层数:", N)
print("compress_ratios:", tc["compress_ratios"])
print("engram_layer_ids:", tc["engram_layer_ids"], "kv_source:", tc["kv_source_layer_ids"])
