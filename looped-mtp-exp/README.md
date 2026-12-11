# looped-mtp-exp —— 循环/树形 MTP 实验目录（可独立重启）

本目录把 **QFN 循环 MTP（已归档）** 与 **Qwen3.8-27B-FP8 稠密 MTP 蒸馏 + 树形验证 + PR v2（已完成 Phase 4）** 的代码、数据、模型与报告收拢到一处，作为下一轮工作的起点。

- 生成日期：2026-12-11
- 代码基线：`xiaotu-sglang-looped-mtp` @ `83e0f06`（`feat/looped-mtp`）；`xiaotu-sglang` @ `f0a7341`（leh 本目录所在 worktree）
- 结论报告：[REPORT_QWEN38_27B_DENSE_MTP_PR_SUMMARY_2026-12-11.md](docs/REPORT_QWEN38_27B_DENSE_MTP_PR_SUMMARY_2026-12-11.md)
- 验收汇总：[phase4_acceptance_summary.json](code/qwen38_pr/results/phase4_acceptance_summary.json)（`status: completed`）

## 0. 模型身份（重要）

`models/` 下四个目录都是 **`Qwen/Qwen3.8-27B-FP8` 的 MTP draft（草稿）层**，不是独立模型：
1 层 Dense Full-Attention MTP（`mtp.layers.0`，BF16 约 0.85 GB / FP8 约 0.42 GB），由 50K On-Policy
池对教师蒸馏得到，必须通过 SGLang `--speculative-draft-model-path` 挂到主干预挂载才能用。
`control_50k` = 单通 Control 组；`pr_v2_50k` = PR v2 补训 2065 步获胜权重（含 `pr_weights.safetensors`）。
四个 `mtp.safetensors` 因超过 GitHub 单文件 100 MiB 限制（无 LFS）按 90 MiB 切片，还原见
[models/README.md](models/README.md) 与 `scripts/reassemble_models.py`。

## 1. 目录结构

```
looped-mtp-exp/
├── README.md                     # 本文件：环境、复现步骤、门禁、已知坑
├── MANIFEST.json                 # data/ 与 models/ 逐文件 sha256 + 字节数（脚本生成）
├── docs/                         # 全部报告与计划（9 份）
│   ├── PLAN_QWEN38_27B_PARALLEL_RECONSIDERATION.md
│   ├── REPORT_QWEN38_27B_DENSE_MTP_PR_SUMMARY_2026-12-11.md
│   ├── ARCHIVE_QFN_LOOPED_MTP_2026-12-10.md      # QFN 循环 MTP 归档（循环无收益）
│   └── LOOPED_MTP_*.md                           # QFN 6 份阶段报告
├── code/
│   ├── qfn_looped_mtp/looped_mtp_engine.patch     # QFN 循环 MTP 引擎改动（5 文件，1848 行 diff）
│   └── qwen38_pr/                                 # Qwen3.8-27B PR v2 全链路脚本（23 个脚本 + results/71 份 JSON）
├── data/
│   ├── pool_final/            # 50K On-Policy Prompt 池（44,055 train / 5,945 val，67 MB）
│   ├── token_maps/            # hot_32k / hot_64k / onpolicy_32k / onpolicy_64k（.pt，1.6 MB）
│   └── prompts/               # prompts_val64_short.json、prompts_val32_long_1k_4k.json
├── models/
│   ├── control_50k/{bf16,fp8}/   # 50K 蒸馏 Control 草稿（mtp.safetensors 849 MB/份）
│   └── pr_v2_50k/{bf16,fp8}/     # PR v2 草稿 + pr_weights.safetensors（32 MB）
└── scripts/                   # make_manifest.py、fetch_remote_assets.sh（远端大文件拉取）
```

## 2. 远端环境（本目录是本地副本；训练/压测在 musa 上跑）

| 项 | 值 |
|---|---|
| 远端 | `ssh musa`（`<musa-ip>`，用户 `<remote-user>`） |
| 容器 | `qfn-looped-mtp-50k`（运行中；`NetworkMode=host`） |
| 路径映射 | 脚本与结果 `/home/<remote-user>/s5000/qwen38_27b_pr/` ↔ 容器 `/h/qwen38_27b_pr/`；数据与导出 `/data/s5000/qwen38_27b_pr/` ↔ 容器 `/d/qwen38_27b_pr/` |
| 模型 | `/data/models/Qwen/Qwen3.8-27B-FP8`（28.77 GiB，block-128 FP8 E4M3，64 层，`H=5120 I=17408`） |
| SGLang | `/h/sgl-musa-0516`（容器内；11 项 PR v2/Logit 去重/FutureMap 补丁应由 `code/qwen38_pr/patch_pr_sglang.py --apply` 生成） |
| 硬件 | 8× MTT S5000 80 GB；本项目单卡 `TP=1`（`MUSA_VISIBLE_DEVICES=0`） |

> 注意：`/h/sgl-musa-0516` 在宿主机上不可见（只在容器内挂载），本地无法直接 `ls`。补丁状态用容器内 `python3.10 /h/qwen38_27b_pr/patch_pr_sglang.py --sgl-root /h/sgl-musa-0516 --check` 校验（期望 11 个文件全部 `marker=True`）。

## 3. 复现步骤（从零到 Phase 4 验收）

所有命令都在 **musa 宿主机**执行；脚本已随本目录提供（`code/qwen38_pr/`，上传到 `/h/qwen38_27b_pr/` 后使用）。

```bash
# 0) 预检：8 卡空闲 + 容器在跑 + 补丁就绪
ssh musa 'python3 -c "import subprocess;o=subprocess.check_output([\"mthreads-gmi\"]).decode();n=sum(1 for l in o.splitlines() if \"MTT S5000\" in l and \" 0MiB(\" in l);print(\"FREE_GPUS:\",n)"'
ssh musa 'docker exec qfn-looped-mtp-50k bash -lc "cd /h && python3.10 /h/qwen38_27b_pr/patch_pr_sglang.py --sgl-root /h/sgl-musa-0516 --check"'

# 1) Phase 1-3（抽取教师 logits → DDP 蒸馏 → PR v2 补训 → 离线评测 → 导出）
#    脚本：step1_extract_teacher_qwen38.py / step2_train_pr_ddp.py / eval_pr_v2_nondup_eval.py / export_mtp_checkpoint.py

# 2) Phase 4 短文本矩阵（示例：Control 50K K=6，BS=1/4/8）
python3 /home/<remote-user>/s5000/qwen38_27b_pr/run_matrix_case.py --name p4_mat_ctrl_64k_k6_m16 --port 30051 \
  --bs-list 1 4 8 --prompts /h/looped_mtp/prompts_val64_short.json --prompts-bs1 16 --prompts-multi 32 --max-new-tokens 256 \
  --env MUSA_VISIBLE_DEVICES=0 --env TP_SIZE=1 --env MAX_RUNNING_REQUESTS=8 --env CUDA_GRAPH_MAX_BS_DECODE=8 \
  --env SPEC_ALGO=EAGLE --env SPEC_STEPS=6 --env SPEC_TOPK=2 --env SPEC_DRAFT_TOKENS=16 \
  --env 'EXTRA_ARGS=--speculative-draft-model-path /d/qwen38_27b_pr/exports/control_50k/bf16 --speculative-draft-model-quantization unquant --speculative-token-map /h/qwen38_27b_pr/token_maps/qwen38_27b_onpolicy_64k.pt'

# 3) Phase 4 长文本矩阵（BS=1/4，1K-4K prompt）
python3 /home/<remote-user>/s5000/qwen38_27b_pr/run_matrix_case.py --name p4_long_ctrl_64k_k5_m16 --port 30051 \
  --bs-list 1 4 --prompts /h/qwen38_27b_pr/prompts_val32_long_1k_4k.json --prompts-bs1 16 --prompts-multi 32 --max-new-tokens 256 \
  --env MUSA_VISIBLE_DEVICES=0 --env TP_SIZE=1 --env MAX_RUNNING_REQUESTS=8 --env CUDA_GRAPH_MAX_BS_DECODE=8 \
  --env SPEC_ALGO=EAGLE --env SPEC_STEPS=5 --env SPEC_TOPK=2 --env SPEC_DRAFT_TOKENS=16 \
  --env 'EXTRA_ARGS=--speculative-draft-model-path /d/qwen38_27b_pr/exports/control_50k/bf16 --speculative-draft-model-quantization unquant --speculative-token-map /h/qwen38_27b_pr/token_maps/qwen38_27b_onpolicy_64k.pt'

# 4) 汇总与验收
python3 build_phase4_summary.py     # 读 results/p4_*.json，写 phase4_acceptance_summary.json
```

## 4. 每组压测的强制门禁

1. `ruler` 判定 `PASS` 且 `C1=C2=C3=0.0`（确定性/因果性/prefill-decode 一致）；
2. 每个 BS 的 `musa_graph_true_pct == 100.0`；
3. `http_errors_count == 0` 且 `error_lines_count == 0`，顶层 `full_log_error_lines_count == 0`；
4. 压测前后 `FREE_GPUS == 8`（口径：`mthreads-gmi` 中同时含 `MTT S5000` 与 ` 0MiB(` 的行数；`run_matrix_case.py` 自带断言）。

## 5. 已知坑（本轮实测）

1. **单卡 M=16 必须带 `MAX_RUNNING_REQUESTS=8 CUDA_GRAPH_MAX_BS_DECODE=8`**，否则 Hybrid GDN 48 层 `intermediate_ssm_state_cache` 按 48 路分配会 OOM。
2. **BF16 草稿导出必须加 `--speculative-draft-model-quantization unquant`**；漏加会导致草稿按 FP8 解释而数值错乱。
3. **`onpolicy_32k` + 导出蒸馏草稿会挂死**：BS=1 decode 中段静默（约 180/256 token、≈53–55 步）→ 300s watchdog → 0 成功请求。BF16 与 FP8 草稿都复现；同长度 native + `hot_32k` 通过，故不能判定 map 损坏，根因未定位（py-spy 权限不足、无 coredump）。**先用 `onpolicy_64k`**。
4. **`p4_mat_ctrl_32k_k5_m16`/`p4_mat_ctrl_32k_fp8_k5_m16` 两条 FAIL 保留在 results 中**，不要当成可用配置。
5. 长文本只测到 BS=4（M=16 + 1K–4K prompt 的显存约束）；BS=8 需单独评估 KV/GDN 占用。
6. case 名里的 `32k/64k` 指 **token map 版本**，不是 `--context-length`。

## 6. 上线推荐（本轮结论）

| 场景 | 配置 | 实测 |
|---|---|---|
| 默认（长文本为主，BS≤4） | Control 50K + `bf16` 草稿（`unquant`）+ K=5/tk=2/M=16 + `onpolicy_64k` | 长文本 BS=4 **64.92 tok/s**，gamma 4.28 |
| 短文本为主（BS=8） | 同上，K=6 | **216.83 tok/s**，gamma 4.63（比 K=5 高 4.6%） |
| 高并发（BS≥8） | 建议 M=4–8（待补测） | 链式 M=4 在 BS=8/16 为 257.23/366.91 tok/s |
| 禁用 | `onpolicy_32k` + 导出草稿；PR v2 真机部署 | 前者挂死；后者短文本 −4.7%、长文本 −4.9% |

## 7. 未纳入本目录的内容

- **训练检查点**（`/data/s5000/qwen38_27b_pr/ckpts/`，control_50k 1.6 G、pr_v2_50k_resumed 1.7 G 等共约 8 G）未本地复制，路径见 `scripts/fetch_remote_assets.sh`；
- **全量 50K prompt 池的原始抽取数据**（shards、teacher logits）在 `/d/qwen38_27b_pr/shards_50k/`；
- **QFN 循环 MTP 的运行脚本与结果**（177 文件，6.6 MB）归档在 `code/qfn_looped_mtp/looped_mtp_archive/`（原 `tools/looped_mtp/`，逐文件 md5 校验后迁移），引擎补丁在 `code/qfn_looped_mtp/looped_mtp_engine.patch`；
- 通用踩坑与纪律：`xiaotu-sglang-looped-mtp/dev-docs/MUSA_PERF_PITFALLS.md`、`USER_QA_LEDGER.md`、`IRON_RULES.md`（不复制，避免过期副本）。
