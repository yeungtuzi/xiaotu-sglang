# 工作计划：Qwen/Qwen3.8-27B-FP8（原生 FP8 Dense 27B）在 MTT S5000 上的 Parallel Reconsideration（EAGLE-3.1）研发计划

- **目标模型**：`Qwen/Qwen3.8-27B-FP8`（本地落地路径 `musa:/data/models/Qwen/Qwen3.8-27B-FP8`，仓库总量 81 文件 / 66 个按层 safetensors 分片，共 **28.77 GiB**）
- **量化口径（实查 `config.json`）**：`quant_method="fp8"`, `fmt="e4m3"`, `activation_scheme="dynamic"`, `weight_block_size=[128, 128]`；主干与 `mtp.layers.0` 线性权重为 FP8，LayerNorm、GDN 递归参数（`conv1d / A_log / dt_bias / in_proj_*`）、视觉编码器及 `mtp.fc / mtp.*norm` 保留 BF16。
- **理论与工程依据**：
  - 论文方案：《*Give the Drafter a Second Chance to Guess: Parallel Reconsideration for Speculative Decoding*》（`arXiv:2611.05724`，2026-11）及 NVIDIA `NeMo AutoModel` 参考实现（`nemo_automodel.components.speculative.eagle.parallel_reconsideration`）
  - 前置经验教训：[ARCHIVE_QFN_LOOPED_MTP_2026-12-10.md](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/dev-docs/ARCHIVE_QFN_LOOPED_MTP_2026-12-10.md)（标记：`qfn-looped-mtp试验-循环本身无收益`）
- **目标硬件**：`MTT S5000 80GB`（`MP31`，原生 FP8 峰值 **1,000 TFLOPS** / 1.6 TB/s = **625 FLOPs/Byte**，算力相对带宽比高于 H100 `591` / H200 `412` / B200 `562`）。**主战场为单卡 `TP=1` 部署**（权重仅 `~28.8 GB`，净留 `~50 GB` 给 KV/GDN 状态，且完全消除 TP All-Reduce 通讯延时），同时辅以 `TP=2`（`3.2 TB/s`）高带宽对比组。

---

## 1. 为什么切换至 `Qwen/Qwen3.8-27B-FP8` 才能释放该方案价值？

基于远端实抓 `Qwen/Qwen3.8-27B-FP8` `config.json` 与 `sgl-musa-0516` 源码核查，关键条件对比如下：

| 关键维度 | 已归档 QFN (`Qwen3.8-Flash-Next`) | 新基座 `Qwen/Qwen3.8-27B-FP8` | 对 S5000 + PR 的工程影响 |
| --- | --- | --- | --- |
| **FFN 结构** | `E=512, topk=10` 超细粒度 MoE | **纯 Dense SwiGLU**（`H=5120, I=17408`，64 层，**block-128 FP8 E4M3**） | **Verify 扩树宽不再放大 HBM 权重搬运量**，一次读权重对应更宽验证树，直接榨干 MP31 原生 1,000 TFLOPS FP8 闲置算力 |
| **单卡部署形态** | MXFP4/FP8 仍占 ~37 GB×2（必须 `TP=2`） | **总权重仅 `28.77 GiB`** | **支持 S5000 80GB 单卡 `TP=1`**：省去所有 TP All-Reduce 延迟，单机 8 卡可开 8 路并发服务 / 抽取 |
| **Attention 结构** | 定制 QSA 稀疏注意（锁死 `topk=1` 链式） | **3:1 混合**：48 层 Gated DeltaNet + 16 层 Gated GQA（`Q=24, KV=4, hd=256`） | SGLang `hybrid_linear_attn_backend.py:619` **已实现 `topk > 1` 树形验证路径**（`retrieve_next_token / sibling / parent` + `scatter_mamba_states_after_mtp_verify`） |
| **MTP 草稿头** | 1 层完整 QSA + 512 专家 MoE（4.86 GiB BF16） | **1 层纯 Dense Full-Attention MTP**（`qwen3_5_mtp.py`，`full_attention_interval=1`，FP8 约 **~0.42 GB** / BF16 约 **~0.85 GB**） | **可直接并行重跑整层（含 Attention + `ReconsiderationKV`）**，不再被迫砍成无注意力的纯 FFN |
| **树扩展安全** | 串行覆盖原分布（`k=1` 倒扣 `-59`） | **Parallel Reconsideration 并行挂树** | 再思考分支追加到 Draft Tree 旁支，**原 `R=1` 路径 100% 保留**，理论上零倒退 |
| **共性风险点** | `vocab_size = 248,320`（双跑 `lm_head` 贵） | 同样 `vocab_size = 248,320` | **必须作为高优先级测试项**：实测单卡无 TP AllGather 后的 248K `lm_head` 开销，并在草稿侧准备 **Top-32K/64K 高频词表裁剪映射** |

---

## 2. 分阶段实施路线与 Go/No-Go 门控

### Phase 0：FP8 模型完整性校验、S5000 FP8 算子核查与最小冒烟（预估 0.5 天）
- **任务明细**：
  1. 校验 `/data/models/Qwen/Qwen3.8-27B-FP8` 全部 66 个 `.safetensors` 分片与 `model.safetensors.index.json` 映射一致性。
  2. 以 **单卡 `TP=1`**（~28.8 GB 权重 + ~50 GB KV/GDN 状态）为主、**`TP=2`**（3.2 TB/s 聚合带宽）为辅，在 `sgl-musa-0516` 上拉起 `Qwen3_5ForConditionalGeneration` + `Qwen3_5ForCausalLMMTP`。
  3. **重点兼容与 MUSA FP8 踩坑排雷**：
     - **block-[128,128] FP8 GEMM 核校验**：参照 [MUSA_PERF_PITFALLS.md](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/dev-docs/MUSA_PERF_PITFALLS.md) 第 33 行教训（Triton FP8 MMA 仅 `0.5–3.4 TFLOPS`，而厂商 `_scaled_mm` / TileLang 可达 `256–365 TFLOPS`）和 `fp8_kernel` 配置，确认 Dense block-128×128 FP8 GEMM 实际走厂商高效核，而非退化为慢速 Triton FP8 路径或运行时全反量化回 BF16；
     - 检查 `qwen3_5_mtp.py:116` `get_model_config_for_expert_location()` 对非 MoE（无 `num_experts`）配置是否报错，以及 `qwen3_5_mtp.py` 对 `weight_block_size=[128,128]` FP8 权重（或反量化加载）的兼容性；
     - 运行 `ruler.py` 验证确定性/因果性/Prefill-Decode 一致性全 `0.0 PASS`。
- **交付门控**：`TP=1` 与 `TP=2` 均可无错拉起、FP8 GEMM 跑在厂商/高效路径、`ruler.py` 全 `0.0`、`FREE_GPUS=8` 回收正常。

### Phase 1：S5000 Roofline 实测与 GDN Tree-Verify 摸底（预估 1 天）
- **任务明细**：
  1. 复用留出集 `prompts_val64_short.json`（及新增 `1K~4K` 上下文样本），在 **`TP=1`（重点）与 `TP=2`** 的 `BS=1 / 4 / 8 / 16` 下实测四条原生 FP8 基线：
     - 无投机 Decoding（Decode/E2E 基线）；
     - 链式 MTP（`topk=1, K=3 / 5 / 6`）；
     - **树形 MTP（`topk=2 / 4, num_draft_tokens=8 / 16 / 24 / 32`）**。
  2. 分段 Profiling（`draft` / `verify` / `draft_extend` / `lm_head`）：
     - 测出 `Qwen3.8-27B-FP8` 在 S5000 上 **`T_verify(M)` 随树大小变化的真实斜率**（验证 Dense FP8 模型在 `M=7 → M=24~32` 间是否保持几乎平坦的 Roofline 平台）；
     - 测出 1 层 Dense MTP 的 `T_draft(batch=1)` vs `T_draft(batch=2/4)` 与单卡下 `248K lm_head`（无 AllGather 通信开销，仅单卡 GEMM）占比。
- **Go/No-Go 门控 #1（必须全过才进 Phase 2）**：
  - `topk > 1` 树形验证下 `hybrid_linear_attn_backend` + `scatter_mamba_states_after_mtp_verify` 100% 通过 `ruler.py`、MUSA Graph `100.0%`、`err == 0`；
  - Target `verify` 从 `M=7` 扩到 `M=24` 的时延增幅显著收敛（确认 Dense FP8 真正吃到 S5000 算力掩盖红利）。

### Phase 2：按 `arXiv:2611.05724` 落地「Parallel Reconsideration + 挂树验证」引擎（预估 2 天）
- **严格对齐原论文，禁止重蹈 QFN 串行覆盖老路**：
  1. **静态 Shape 并行再思考（无动态分支，100% MUSA Graph）**：
     - 基于首轮输出特征不确定度（熵 / top-1 概率 / 共享 `Halt Gate` logit），选取固定预算槽位（如 top-$m$ 犹豫位置）通过 `MTPSelfQuery` 生成转向查询；
     - 将待再思考 token 与常规下一草稿步拼成同一静态 batch，**一次并发穿过 1 层 Dense `mtp.layers.0`**，并配合 `ReconsiderationKV`（未提交旋转 K/V 缓存）实现**带完整注意力的第二眼重算**。
  2. **Stick-Breaking 门控 + Draft Tree 旁支挂载**：
     - 保留原本 `R=1` 树节点不动，将再思考产生的替代候选作为旁支挂载到 `Draft Tree` 中参与 Target 一次性验证（绝不覆盖 `R=1`）。
  3. **大词表优化分支（消融对比）**：
     - 对比「248K 原词表」与「高频 32K/64K Draft 子词表映射（EAGLE-3 draft-vocab pruning）」在 `lm_head` 端与树接收长度上的性价比。
- **Go/No-Go 门控 #2**：零初始化并行挂树（即 `PR` 旁支权重置零退化对照）下，`ruler.py PASS (0.0)`、`musa_graph_true_pct == 100.0%`，单轮耗时增幅 **< 5%**。

### Phase 3：复用 50K Prompt 池开展严格同源对照蒸馏（预估 2–3 天）
- **50K Prompt 池复用审计结论（已实查验证）**：
  - `musa:~/lvllm/mtp_distill_prep/pool/final/`（`44,055` train / `5,945` val，已过 9/9 验收、涵盖 `reasoning / math / code / multiturn / tools` 与 `real_dsh / agy_real`）**可 100% 直接复用**：数据中仅包含标准化 `messages` 与 OpenAI `tools` 结构，未预绑定 QFN token ID；且对比确认 `Qwen3.8-27B` 与 QFN 的 `chat_template.jinja` 渲染契约兼容（差异仅为训练 mask 标签 `{%- generation %} ... {%- endgeneration %}`）。
  - 需用 **`Qwen/Qwen3.8-27B-FP8`** 以单卡多实例（`8 × TP=1` 并发压满！）现场重新自生成 **On-Policy 回复 + Top-K Teacher Logits + Last-Layer Hidden States**，并补充约 `32` 条 `1K~4K` 长上下文评测样本检验 `ReconsiderationKV`。
- **严格同源双对照组 DDP 训练（8 × S5000 `mccl`）**：
  - 训练期 MTP `mtp.layers.0` 展开为 BF16 进行蒸馏（吸取 [musa_index_add_bug_report.md](file:///root/lvllm/ag-repos/musa_index_add_bug_report.md) 教训，严格避开或确认已修复 `index_add_`）。
  - **Control（单通基线组）**：50K On-Policy 蒸馏单通 Dense MTP（配同等预算标准 Tree Verify）；
  - **Treatment（PR 实验组）**：同 50K 数据按 `arXiv:2611.05724` Eq. 6 / NeMo AutoModel `parallel_reconsideration` 配方联合训练 `mtp.layers.0`、`MTPSelfQuery`、共享 Halt Gate（Stick-Breaking）与独立梯度路径；验证完毕后按 `weight_block_size=[128,128]` 重回量化 FP8 或直接保留 MTP BF16（`~0.85 GB`，相比主干 `28.8 GB` 占比极低且零量化损失）。
- **Go/No-Go 门控 #3**：在 `val_1k` 上，同等 Verify 树预算（例如树节点总预算 $B=16$ 或 $24$）下，`PR` 组模拟树接受长度必须稳定超越 `Control` 树组 **`Δγ_tree >= +0.25`** 且分领域全正向。

### Phase 4：S5000 单卡 `TP=1` & `TP=2` 真机端到端验收（预估 1 天）
- **评估矩阵**：
  - 数据集：`prompts_val64_short.json`（短序列对齐）+ 新增 `val64_long_1k_4k.json`（检验长上下文下 GDN 树形验证与 `ReconsiderationKV` 收益）。
  - 并发档位：重点验证 **单卡 `TP=1`（`BS=1 / 4 / 8 / 16`）**，并与 `TP=2` 对照，同时确认多波 `BS=8` 是否仍受上游 `muDNN Concat::Run err 700` 影响。
  - 对照方：`No-Spec` vs `Native Chain MTP` vs `Control 50K Tree` vs `PR 50K Tree`（目标：`PR 50K Tree` 在净 Decode/E2E TPS 上显著打赢同树预算 `Control 50K Tree` **+3%~8%**，相对无投机加速 **2.5×~3.5×**）。

---

## 3. 风险登记与兜底方案

1. **GDN 线性注意在 `topk > 1` 树验证下存在 MUSA 图捕获或状态回滚 Bug**：若 Phase 1 发现 `hybrid_linear_attn_backend.py` 在 `topk > 1` 时 `ruler.py` 不通过，立即定位 `scatter_mamba_states_after_mtp_verify` 与 `retrieve_parent_token` 缓冲映射；若修复周期超 2 天，先退回单卡 FP8+Chain 50K 蒸馏（复用 `50K-R1` 成功路径保底）。
2. **`248K lm_head` 并行加倍导致净收益被吃光**：通过 Phase 2 引入 Draft Top-32K 词表投影映射（训练期交叉熵仅映射核心高频词表），将 `lm_head` 计算/带宽开销压降 ~8×。
3. **SGLang/MUSA 多波 `BS=8` 异步 `err 700`**：在 Phase 0 独立于 QSA 复测一次 `qwen3_5` 架构下的多波 `BS=8` 稳定性，若仍复现则定位 `eagle_draft_cuda_graph_runner` + `muDNN Concat` 的具体对齐/缓冲越界问题并上游修复。
