# data/

| 文件 | 用途 | 来源 |
|---|---|---|
| `prompt_src.txt` | 正确性/速度基准的输入：**真实完整源代码**（sglang 模型文件 229 行） | `repos/sglang-src/python/sglang/srt/models/qwen4_exp_mtp.py`（上游 main @ 98fce73d5） |
| `ids_src.json` | 上述文本的 token id（由模型自带 tokenizer 生成，`tools/gen_ids.py`） | 生成物，可重建 |
