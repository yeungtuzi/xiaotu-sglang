# models/ —— Qwen3.8-27B-FP8 的 MTP **draft 头**（不是独立可推理模型）

本目录四个子目录都是 **`Qwen/Qwen3.8-27B-FP8`（稠密 27B，64 层，block-128 FP8 E4M3）的 MTP 草稿层**
（`mtp.layers.0`，1 层 Dense Full-Attention MTP，约 0.85 GB BF16 / 0.42 GB FP8），
由 50K On-Policy 池对教师模型做蒸馏得到。**不能单独加载推理**：必须与主干
`/data/models/Qwen/Qwen3.8-27B-FP8` 一起，通过 SGLang 的
`--speculative-draft-model-path` 挂载使用。

| 目录 | 是什么 | 训练配方 | 大小 |
|---|---|---|---|
| `control_50k/bf16/` | Control 组草稿（单通 MTP），BF16 | 50K On-Policy 蒸馏，Control 单通（`R=1`），无 PR | `mtp.safetensors` 811 MiB |
| `control_50k/fp8/` | 同上，Block-128 FP8 重量化 | 同上，导出后重量化 | `mtp.safetensors` 456 MiB |
| `pr_v2_50k/bf16/` | PR v2 组草稿（含再思考权重），BF16 | 50K 蒸馏 + PR v2 补训 2065 步（胜出权重） | `mtp.safetensors` 811 MiB + `pr_weights.safetensors` 31 MiB |
| `pr_v2_50k/fp8/` | 同上，Block-128 FP8 | 同上 | `mtp.safetensors` 456 MiB |

配套 tokenizer 文件（`config.json`、`tokenizer.json`、`vocab.json` 等）从主干
`Qwen3.8-27B-FP8` 实体化复制而来（原目录里是指向 `/data/models/...` 的符号链接）。

## 为什么切成 `.part-NN`

GitHub 单文件上限 **100 MiB**（该仓库未启用 Git LFS：无 `git-lfs` 二进制、`.gitattributes`
无 `filter=lfs`）。超过 100 MiB 的 4 个 `mtp.safetensors`（811 / 811 / 456 / 456 MiB）按
**90 MiB** 切片提交；31 MiB 的 `pr_weights.safetensors` 与其余小文件不切。

## 还原与校验

```bash
python3 scripts/reassemble_models.py
# 拼接全部 .part-* → 原始文件名，并用 MANIFEST.json 里的 sha256 校验
```

原始文件的 sha256 均已记录在仓库根 `MANIFEST.json`（`sections.models.files[*].sha256`）。

## 使用方式（远端 musa，单卡 TP=1）

```bash
--speculative-draft-model-path /d/qwen38_27b_pr/exports/control_50k/bf16 \
--speculative-draft-model-quantization unquant          # BF16 导出必须带；FP8 目录不加
```

实测结论见 [../docs/REPORT_QWEN38_27B_DENSE_MTP_PR_SUMMARY_2026-12-11.md](../docs/REPORT_QWEN38_27B_DENSE_MTP_PR_SUMMARY_2026-12-11.md)：
Control K=5/K=6 为当前最优；PR v2 真机净负；`onpolicy_32k` 组合会挂死。
