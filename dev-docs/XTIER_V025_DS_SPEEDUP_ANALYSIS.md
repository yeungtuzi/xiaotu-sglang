# `xtier v0.2.2–v0.2.5` 对 DS4.1-1214 无损加速评估与融合记录

> 分支：`feat/ds-speedup`（基于 `master` `5049786`）  
> 参考上游：`https://github.com/a775828b-dot/xtier`（`v0.2.2` – `v0.2.5`，commit `29c213647f`，2026-12-23）  
> 本机 A100 SGLang 基线：`98fce73d`（生产 `:8700` 运行中，本轮开发全程零接触、零重启）

---

## 1. 逐项评估与处置矩阵

| 上游版本 | `xtier` 特性 | 上游实测收益（RTX PRO 5000） | 本仓状态 / 处置 | 代码落点与默认开关 |
|---|---|---|---|---|
| `v0.2.1–v0.2.3` | 置信度生存截断（`compact bs≥1`）+ 填充行跳过 MoE + W-TinyLFU + 纯 GPU Context Recall + XTUP v2 注水 + AVX-512 SwiGLU + `drop-cache` 默认开启 | `c1 +5–19%`, `c4 +15–29%` | **已在 Phase 1–3 合入** | `a100/dspark_adaptive.py`, `a100/cuda_hybrid_moe.py`, `a100/dspark_recall.py` |
| **`v0.2.2`** | **Recall 多模态 62-bit `pad_value` 哨兵清洗**（防 `>= 1_000_000` 哨兵写入 `draft_tokens` 致 embedding 越界崩服） | 修复崩溃 | **已合入 `feat/ds-speedup`** | `a100/dspark_recall.py`（默认生效；含 `has_grammar` 跳过） |
| **`v0.2.5` B2** | **严格 `TVD=0` `stochastic_sam_mix`**（`T>0` 时先量化存储 `z_stored` 再读回算精确 `alpha_eff`，BF16 下仍保 `TVD=0` 并保留非命中词表 logits） | 非贪心采样无损提速 | **已合入 `feat/ds-speedup`** | `a100/dspark_recall.py`（`XTS_DSPARK_RECALL_STOCHASTIC_ALPHA=0.75`，Triton + PyTorch 双路径） |
| **`v0.2.5` B2** | **Dinkelbach 精确更新率截断**（`k* = argmax (1 + cumsum(S)) / C(k+1)`，锚定 `sps-table` 平滑阶梯平台） | 更准的 MoE 行跳过边界 | **已合入 `feat/ds-speedup`** | `a100/dspark_adaptive.py`（`XTS_DSPARK_DINKELBACH=0`，待空闲卡 A/B 后切换） |
| **`v0.2.5` B2** | **解耦 DSpark Superblock**（`draft_gamma=5` 原生训练宽 vs `verify_stride=12`，普通步走 6-tok 图、Recall 超块命中开 12-tok 图，紧凑图档剪枝） | `500K +32.7%`, `agent_bench +11.2%` | **已合入 `feat/ds-speedup`（含 TP=2 `cpu_group` 防死锁广播）** | `a100/dspark_superblock.py`（`XTS_DSPARK_SUPERBLOCK=1`；默认 `block_size=5` 时零开销旁路） |
| **`v0.2.5` A1** | **全秩 W4A16 NVFP4（4/6-MSE）私有草稿词表头**（不改目标 `lm_head.weight`，保严格 `TVD=0`） | 显存 `-44%`、投影 `1.82×`（SM120） | **已合入 `feat/ds-speedup`（适配 A100 SM80 Marlin FP4）** | `a100/dspark_draft_lmhead.py`（`XTS_DSPARK_DRAFT_LMHEAD_FP4=0`，待空闲卡 A/B） |
| `v0.2.5` C1 | L0..L19 分层 `8192` 子块 `layer_major_prefill` | `64K` 基础热槽 `37→46`、预填 `+11–39%` | **延后至 Phase 5** | 依赖 SGLang `a0867fb` 的 `LateLayerTail` / `hc_boundary` API 且原实现仅限 `TP=1` / `SM100+` |
| `v0.2.5` A2 | `Mxfp4Scale2b` 2-bit 差值压缩 + `2×405 MiB` 异步 Scale 环 | Host RSS `-43.4 GiB`, `0 swap` | **延后至 Phase 5** | 需修改 `xiaotu-moe` 底层 C++ scale 存储并重跑 AVX-512 数值门与带宽标定 |
| `v0.2.5` B1 | 4-Ring `io_uring READ_FIXED` Engram 表读 | 盘读 `1.81×` | **不适用** | 本仓 A100 Engram 全量常驻宿主机大页内存，解码热路径无盘 I/O |
| `v0.2.5` C2 | SM120 DSA 索引器认证页剪枝（`cert_prune.cuh`） | 默认关 | **不适用** | 仅 SM120 有效，且 `xtier` 在 DS4.1 高旋页上默认关闭 |

---

## 2. 上线前 A/B 验证步骤（须在空闲 GPU 窗口执行，遵循 `AGENTS.md` §0.-1）

1. 先按 `a100/deploy_a100.py --apply-patches` 同步并校验所有补丁 `--check` 全 `[skip]`。
2. 逐项开关独立 A/B（一次只开一个变量）：
   - **私有 NVFP4 4/6-MSE 草稿词表头**：`XTS_DSPARK_DRAFT_LMHEAD_FP4=1`（验证 `c1/c4` `TVD=0` 照抄、draft 显存节省与投影耗时）。
   - **Dinkelbach 截断**：`XTS_DSPARK_DINKELBACH=1`（对比默认 `XTS_DSPARK_TRUNCATE=0.25` 在散文/代码/JSON 混合集上的接受长度与步耗）。
   - **Superblock（stride=12）**：`XTS_DSPARK_BLOCK_SIZE=11 XTS_DSPARK_SUPERBLOCK=1`（确认 `TP=2` 启动捕获图档精简无 OOM、高重复/代码续写单流收益与 `c4` 无回退）。
3. 重点回归：多模态请求（含 `>= 1_000_000` `pad_value`）不越界、`T=0.6` 采样长文零乱码、`TP=2` `bs=1↔4` 并发切换无挂死。
