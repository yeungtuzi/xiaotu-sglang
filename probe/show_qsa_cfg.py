import json
c = json.load(open("/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4/config.json"))
t = c.get("text_config") or c
for k in ("indexer_compress_ratio", "indexer_n_heads", "indexer_head_dim", "indexer_topk", "indexer_budget"):
    print(k, "=", t.get(k))
