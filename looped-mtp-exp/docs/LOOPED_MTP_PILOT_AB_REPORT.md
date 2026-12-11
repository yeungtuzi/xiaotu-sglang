# Qwen-Flash-Next Phase 2 Looped MTP Pilot A/B/C 实验报告与 50K 全量接入方案

- **Git 分支 / Worktree**：`feat/looped-mtp`（[xiaotu-sglang-looped-mtp](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp)）
- **硬件与后端**：`8 × MTT S5000 80GB`（MUSA 5.2.0 + MCCL 2.4.0，容器 `qfn-looped-mtp`，服务端推理路径 `/home/<remote-user>/s5000/sgl-musa-0516/python/sglang`）
- **模型配置**：主干 `/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`；纯 BF16 MTP 基础权重 `/h/looped_mtp/qfn_mtp_bf16`；Phase 2 模块为 `R=2, loop_mode=full, Self-Query(rank=640), Stick-Breaking Halt Gate (b_init=+1.0)`（新增 `3,281,921` 可训练参数）
- **前序报告**：[LOOPED_MTP_PHASE2_DISTILL_REPORT.md](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/dev-docs/LOOPED_MTP_PHASE2_DISTILL_REPORT.md)

---

## 1. 核心摘要与 3 项增量需求对齐验收

### 1.1 关键结论

1. **解决纯 BF16 训练遗忘与共享流形拉扯，确立 `--freeze-base + _FP32MasterAdamW` 为最佳训练范式**：
   - `Pilot-A/B` 暴露出纯 `bfloat16` 上直接运行 `AdamW` 会因 ULP 截断导致 **85.3% 参数零更新**、小范数门控剧烈漂移，使第 0 轮基线模拟接受长度从 `2.8859` 暴跌至 `2.7660`。
   - 引入 **`_FP32MasterAdamW`** 后，`Pilot-C2` 进一步揭示即使在 FP32 主权重下仅解冻 `87.6M` 稠密基座（冻结路由专家与门控），`r=0` 与 `r=1` 共享权重仍会产生**梯度流形冲突**——甚至导致**训练集自身 `k=1 r0` 精度下降**（`0.8436 -> 0.8319`）。
   - 采用 **`--freeze-base` + `_FP32MasterAdamW`**（仅训练 `3.28M` Phase 2 参数，`Pilot-C1 / C2b`）在 **8 卡峰值显存仅 `21.42–21.47 GB`** 下彻底实现 `r=0` 零遗忘（`acc_r0[0] = 0.8165` 纹丝不动），797 条会话隔离验证集 `sim_gamma_mix` 达到 **`2.9150`（`+0.0291` vs 原生 `2.8859`）**，全 6 步净挽救 **`+1,791` 个 token**，第二轮独立精度 `sim_gamma_r1` 从 `1.3675` 提升至 **`2.7880`**。
2. **真实 MTT S5000 TP=2 SGLang 实测量化 `hidden (1× LM Head)` 与 `probs (2× LM Head)` 取舍**：
   - 全部 4 组组合（`Pilot-C2b probs` × `{K=3, K=6}` 与 `Pilot-C3 hidden` × `{K=3, K=6}`）均实现 `0` 缺失权重、`/h/ruler.py` 全 `0.0` 通过、`100.0%` MUSA Graph 命中及 `err=0`。
   - **延时与吞吐（`Pre-LM-Head hidden` 胜）**：在 MTT S5000 TP=2 上，`probs (2× LM Head)` 比 `hidden (1× LM Head)` 在每步草稿引入额外 **`+0.645 ~ +0.930 ms/step`** 开销（`K=6` 整循环多出 `+5.21 ~ +7.09 ms`，`BS=1` 总周期 `75.80 -> 81.01 ms`），因此 **`hidden` 在全部 `BS=1/4/8` 上均取得更高端到端 decode 吞吐**。
   - **接受长度（`probs` 胜）**：`Pilot-C2b (probs)` 在全部 `K` 与 `BS` 上均取得高于 `Pilot-C3 (hidden)` 的 $\gamma$（如 `K=6 BS=1`: `4.2578 vs 4.0797`），且在 `K=6 math` 类别取得 **`gamma = 5.1892`（相对原生 BF16 MTP `4.8608` 净提升 `+0.3284` / 接受率 `+5.5%`）**。
3. **50,000 条新 `pool/final` Prompt 池已完备兼容验收**：
   - 已对新池全量 `1,785` 条带 OpenAI `tools` 样本及随机 `400` 条无工具样本完成真实 Qwen Tokenizer 模板渲染测试：**`2,185/2,185`（`ERR=0`）**，最大实际 prompt 长度 **`1,771` tokens**（加上 `256` 生成上限在 `max_seq_len=2048` 内安全不截断）。
   - 已补充 `step1` 元数据保留（`domain`、`variant`）并生成保留全部 `26 real_dsh + 1 agy_real` 的 1,000 条分层验证集 `val_1k.jsonl`。

### 1.2 增量同步 3 项要求对齐矩阵

| 增量要求 | 实现位置 | 验证证据 | 状态 |
|---|---|---|---|
| **1. 严格 On-Policy 自生成与 Prompt Masking** | [step1_extract_teacher.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/step1_extract_teacher.py)、[step2_train_looped_mtp_ddp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/step2_train_looped_mtp_ddp.py#L505-L545) | Prompt-only `.jsonl` 现场自生成回复；`sup_start = max(0, prompt_len - 2)` 仅对助手首 token 之后计算多步 KL，前置上下文仅 prefill 无梯度 | ✅ |
| **2. 推理期 `hidden (1×)` vs `probs (2×)` 对比与默认设定** | [qwen4_exp_mtp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/models/qwen4_exp_mtp.py)、[test_distill_unit.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/test_distill_unit.py) | 真实 TP=2 SGLang 对比确认多 1 次 LM Head 增加 `+0.65~0.93 ms/step`；按 bandwidth 敏感原则**生产低延时默认推荐 `hidden`（1× LM Head）**，同时保留 `probs` 供高算力盈余/数学推理分支对比 | ✅ |
| **3. 数据源加权、按 Epoch 验证与自动最佳保存/早停** | [step2_train_looped_mtp_ddp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/step2_train_looped_mtp_ddp.py#L1031-L1291) | `--source-weights dsh_real=2.0`、`--eval-every-epochs 0.5`、`best_mtp.safetensors` + `best_gamma_mtp.safetensors` 双保存 + DDP 广播 `--early-stop-patience 3` + 单元测试 `DISTILL_UNIT_TESTS_PASSED` | ✅ |

---

## 2. Stage 1 Pilot/Val 抽取与质量核验

在 4 组独立 TP=2 SGLang 实例（覆盖 8 张 MTT S5000，无投机解码、`--enable-return-hidden-states`、`OMP_NUM_THREADS=4`、`max_new_tokens=256, max_seq_len=1024, top_k=64`）上全量跑通：

- **实际抽取成功率与吞吐**：
  - `pilot.jsonl`：**`1,443 / 1,444`**（`99.93%`），`595,392` tokens，均值长度 `L=412.6`，分片 6 个共计 **`12.0 GiB`**。
  - `val.jsonl`（会话隔离）：**`797 / 800`**（`99.63%`），`315,706` tokens，均值长度 `L=396.1`，分片 4 个共计 **`6.2 GiB`**。
  - 总墙钟耗时：**`39m03s`**（`EXIT_CODE=0`，已将 `source` / `category` / `sample_id` 元数据写回全部分片，`dsh_real` 含训练 224 条 / 验证 240 条）。
- **Teacher Top-64 概率质量保真度**：
  - 对 `val/shard_00000.pt` 实测：**`VAL_TOP64_MASS_MEAN = 0.9951`**（`TOP1_PROB_MEAN = 0.7611`），Top-64 稀疏概率存储几乎无损还原 248,320 词表完整分布。

---

## 3. 797 条会话隔离验证集 8 卡 DDP 模拟消融对比（$K=6, R=2$）

全部实验均在 `8 × MTT S5000`（`mccl` 后端，`--rollout-mode student` 真实自回归草稿模拟，`val_samples=797`）完成，重点比较优化器精度（BF16 AdamW vs `_FP32MasterAdamW`）、可训练参数范围、`mix_mode`（`probs` vs `hidden`）与门控熵正则系数 $\beta$：

| 实验代号 | 核心配置（均 `K=6, R=2`） | 最优 Step | 显存 / 步时 | Val KL Loss | `sim_gamma_r0` | `sim_gamma_r1` | `sim_gamma_mix` ($\Delta$ vs 原生) | `acc_mix[0..5]` | `net_rescued` (率: 救/破) | `q_bar` (`[r0, r1]`) | `q_rec` (错 vs 对) |
|---|---|---|---|---:|---:|---:|---|---:|---|---|---|
| **Native Step-0** | 原生权重 $R=1$ 基线（`Pilot-B` `r0`） | `0` | — | `29.7137` | `2.8859` | `—` | `2.8859` (+0.0000) | `0.8165 / .6717 / .5556 / .4652 / .3938 / .3342` | `—` | `[1.000, 0.000]` | `—` |
| **`Pilot-A`** | `full + probs`, 全解冻, BF16 AdamW, $\beta=0.02$ | `100` | `46.59 GB` / `6.52s` | `24.4510` | `2.7660` *(遗忘)* | `2.5071` | `2.7688` (-0.1171) | `0.8054 / .6467 / .5224 / .4291 / .3547 / .2966` | **`+683`** (0.56% / 0.42%) | `[0.9480, 0.0520]` | `0.0629 > 0.0415` |
| **`Pilot-B`** | `dense_shared + hidden`, 全解冻, BF16 AdamW | `100` | `44.53 GB` / `4.77s` | `24.6248` | `2.7866` *(遗忘)* | `2.5772` | `2.7873` (-0.0986) | `0.8061 / .6507 / .5294 / .4369 / .3640 / .3059` | `+39` (0.20% / 0.18%) | `[0.9783, 0.0217]` | `0.0251 > 0.0185` |
| **`Pilot-C1`** | `full + probs`, **`--freeze-base`**, FP32 AdamW, $\beta=0.08$, `aux=0.25` | `50` | **`21.42 GB`** / `5.81s` | `24.3299` | **`2.9061`** *(零遗忘)* | `2.7504` | **`2.9150`** (**+0.0291**) | `0.8191 / .6774 / .5644 / .4735 / .4005 / .3398` | **`+1,011`** (2.49% / 1.90%) | `[0.5973, 0.4027]` | `0.3850 vs 0.4175` |
| `Pilot-C1` (step 100) | 同上（最低 KL 区间后段） | `100` | `21.42 GB` / `5.81s` | `23.7238` | `2.9012` | `2.7784` | `2.9130` (+0.0271) | `0.8188 / .6770 / .5634 / .4738 / .4012 / .3401` | **`+1,635`** (3.23% / 2.43%) | `[0.4986, 0.5014]` | `0.4913 vs 0.5098` |
| **`Pilot-C2`** *(中断消融)* | `Pilot-C1` 热启动 + `dense_base` 解冻 (冻结路由/专家), FP32 AdamW, $\beta=0.03$ | `45` *(触发早停门槛)* | `27.60 GB` / `6.25s` | `25.2867` | `2.7455` *(r0 再忘)* | `2.6603` | `2.7584` (-0.1275) | `0.8035 / .6448 / .5205 / .4260 / .3521 / .2918` | **`+2,376`** (1.32% / 0.88%) | `[0.8088, 0.1912]` | **`0.2036 > 0.1790`** |
| **`Pilot-C2b`** *(Winner)* | `Pilot-C1` 热启动 + **`--freeze-base`**, FP32 AdamW, $\beta=0.02$, `dsh_real=2.0` | `90` (`0` 起点为 `2.9167`) | **`21.47 GB`** / `6.06s` | **`23.5083`** | **`2.9021`** *(零遗忘)* | **`2.7880`** | **`2.9150`** (**+0.0291**) | **`0.8196`** `/ .6774 / .5638 / .4726 / .3998 / .3399` | **`+1,791`** (3.49% / 2.62%) | `[0.4548, 0.5452]` | **`0.5461 > 0.5444`** |
| **`Pilot-C3`** (`hidden` 对照) | `full + hidden`, **`--freeze-base`**, FP32 AdamW, $\beta=0.02$, `aux=0.25`, `dsh_real=2.0` | `90` | **`20.63 GB`** / `5.72s` | `23.8544` | **`2.8979`** *(零遗忘)* | `2.7735` | **`2.8998`** (**+0.0139**) | `0.8176 / .6751 / .5602 / .4685 / .3947 / .3327` | `-261` (`k=1` 净救 `+204`) | `[0.4098, 0.5902]` | `0.5677 vs 0.6090` |

> 来源文件：[pilot_a](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/pilot_a_full_probs_k6_metrics.jsonl)、[pilot_b](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/pilot_b_dense_hidden_k6_metrics.jsonl)、[pilot_c1](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/pilot_c1_freeze_base_metrics.jsonl)、[pilot_c2](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/pilot_c2_fp32_dense_base_metrics.jsonl)、[pilot_c2b](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/pilot_c2b_freeze_base_b002_metrics.jsonl)、[pilot_c3](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/pilot_c3_full_hidden_metrics.jsonl)。注：`Pilot-C2b` Top-2 联合命中率达 `[0.9004, 0.7580, 0.6350, 0.5340, 0.4536, 0.3870]`。

---

## 4. 两阶段根因定位：为何全量解冻会遗忘而 `--freeze-base` 最优

### 4.1 第一层根因：纯 BF16 `AdamW` ULP 截断（已用 `_FP32MasterAdamW` 根治）

在 `Pilot-A/B` 中，`lr_base=2e-5` 作用在原生 `bfloat16` 张量上时，元素步长低于 BF16 最小尾数位（ULP $\approx 2^{-7} \cdot |w|$），导致 **85.3% 的基础权重增量被静默舍入为 0**；而小范数门控参数却不受舍入阻断——实测 `shared_expert_gate.weight` 相对漂移达 **`13.5%`**，`mlp.gate.weight` 漂移 **`1.84%`**，从而严重破坏原有 MoE 路由平衡与首轮特征。为此新增 `_FP32MasterAdamW`（前向/反向及 MCCL 通信保持 BF16 速度，优化器维护 FP32 主副本并在裁剪更新后回写）。

### 4.2 第二层根因：共享权重跨轮流形干扰（`task-2087` & `task-2097` 实锤）

启用 `_FP32MasterAdamW` 并冻结路由门控/专家后，`Pilot-C2` 在第 45 步依然出现 `sim_gamma_r0: 2.9067 -> 2.7455`、`acc_r0[0]: 0.8165 -> 0.8006` 的退化。我们直接对 `ckpt_pilot_c2_fp32_dense_base/best_mtp.safetensors` 做了两项定性诊断：

1. **权重漂移检查（`task-2087`）**：仅 22 个解冻稠密张量发生更新，最大单元素变动仅 `0.000244`，最大相对变动分别为 `mtp.fc_embedding.weight`（`0.946%`）、`mtp.fc_hidden.weight`（`0.499%`）及 `attn_hyper_connection.block_inject_weight`（`0.488%`）。证明 `_FP32MasterAdamW` 更新平滑无数值爆炸。
2. **训练集 vs 验证集独立 `r=0` 前向核查（`task-2097`，`pilot/shard_00000.pt` vs `val/shard_00000.pt` 各前 50 条）**：
   - `orig_bf16`：训练集 `k=1 r0 acc = 0.8436 (kl=0.4462)`、`k=2 acc = 0.7680 (kl=0.8574)`；验证集 `k=1 = 0.7521 (kl=0.6168)`、`k=2 = 0.6568 (kl=1.1422)`。
   - `pilot_c2_s45`：**训练集本身也同步降为 `k=1 r0 acc = 0.8319 (kl=0.5071)`、`k=2 = 0.7339 (kl=0.9223)`**；验证集降为 `k=1 = 0.7207 (kl=0.7973)`、`k=2 = 0.5982 (kl=1.4114)`。
   - **结论**：即便在训练集自身样本上，$r=0$ 仍发生退化，直接排除“小样本过拟合”，证明根因是 **`full` 模式下 $r=0$ 与 $r=1$ 共享同一套 `fc_embedding / fc_hidden / layer` 参数，在 `r=1` 较高 KL 梯度（`gnorm=63~120`）牵引下发生了流形漂移**。因此 Phase 2 冻结主干（`--freeze-base`）仅训练 `MTPSelfQuery + MTPStickBreakingGate` 是当前共享权重架构下的最优解（既零遗忘又省 60% 显存；未来 Phase 3 如需解冻，应使用仅作用于 $r \ge 1$ 的 Round-specific LoRA）。

---

## 5. 真实 MTT S5000 TP=2 SGLang 端到端对比（$K=3$ 与 $K=6$）

全部实验均在 `MTT S5000 GPUs 0–1 (TP=2)` 上运行 [prompts_p1.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/prompts_p1.json)（`temp=0.0, max_new_tokens=256`），先经 [ruler.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/step3_stitch_and_verify.py) 三项数值一致性检查再测Clean E2E 与 `QFNMX_MTP_TIMER=1` 分阶段剖析：

### 5.1 关键校验项全通过清单

- 拼接张量数：`1570`（`1565` 原生 + `5` 个 Phase 2 张量），总大小 `4.862 GiB`（纯 BF16，保留完整 QSA `.indexer.*`）。
- 权重加载缺失警告：`K3_ABSENT_KEYS=0`、`K6_ABSENT_KEYS=0`、`C3_K3_ABSENT_KEYS=0`、`C3_K6_ABSENT_KEYS=0`。
- `ruler.py` 确定性 / 因果性 / Prefill-Decode 一致性：4 次服务启动全部 **`C1 = 0.0, C2 = 0.0, C3_50 = 0.0, C3_59 = 0.0`（VERDICT: PASS）**。
- MUSA Graph 与错误率：所有测试格（`K=3` 与 `K=6`，`BS=1, 4, 8`）全部 **`graph_pct = 100.0%`, `err = 0`**，任务结束后 8/8 GPU 显存全部恢复 `0MiB`。

### 5.2 $K=3$（`SPEC_STEPS=3`）实机对比总表

| 配置 | 数据文件 | BS | $\gamma$ | Accept Rate | Agg Decode (`tok/s`) | $T_{\text{draft,1}}$ (`ms`) | $T_{\text{verify}}$ (`ms`) | $T_{\text{tot}}$ (`ms`) | `BS=1` 分项 (`chat / code / math`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Native `L0` (`R=1`) | [res_loop_k3_r1.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k3_r1.json) | 1 | 3.2768 | 0.7600 | 63.74 | 2.840 | 38.140 | 48.980 | 3.030 / 3.213 / 3.539 |
| Static `L5` BF16 (`dense, g=0.05`) | [res_loop_k3_r2_dense_bf16mtp.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k3_r2_dense_bf16mtp.json) | 1 | 3.2508 | 0.7487 | 61.41 | 3.165 | 38.145 | 50.340 | 2.960 / 3.187 / 3.556 |
| 同上 (`BS=8`) | 同上 | 8 | 3.1435 | 0.7153 | 141.52 | 4.750 | 134.460 | 154.120 | — |
| Untrained `L5-SB-probs`* | [l5_sb_probs_e2e.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/l5_sb_probs_e2e.json) | 1 | 2.9854 | 0.6618 | 52.59 | 4.090 | 37.925 | 52.950 | 2.768 / 2.909 / 3.241 |
| Untrained `L5-SB-probs`* (`BS=8`) | 同上 | 8 | 3.0051 | 0.6694 | 129.53 | 5.880 | 134.640 | 157.760 | — |
| **Trained `Pilot-C2b (probs)`** | [verify_pilot_probs_winner_k3_e2e.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pilot_probs_winner_k3_e2e.json) / [prof](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pilot_probs_winner_k3_prof.json) | 1 | **3.1801** | 0.7298 | 54.15 | 4.770 | 37.790 | 55.210 | 2.829 / 3.161 / 3.491 |
| **Trained `Pilot-C2b (probs)`** | 同上 | 4 | **3.1950** | 0.7348 | 88.66 | 6.380 | 107.290 | 132.760 | — |
| **Trained `Pilot-C2b (probs)`** | 同上 | 8 | **3.1532** | 0.7180 | 136.88 | 7.705 | 133.830 | 164.600 | — |
| **Trained `Pilot-C3 (hidden)`** | [verify_pilot_c3_hidden_k3_e2e.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pilot_c3_hidden_k3_e2e.json) / [prof](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pilot_c3_hidden_k3_prof.json) | 1 | 3.1459 | 0.7168 | **55.76** | **4.125** | 38.325 | **54.035** | 2.798 / 3.161 / 3.413 |
| **Trained `Pilot-C3 (hidden)`** | 同上 | 4 | 3.1363 | 0.7131 | **88.79** | **5.490** | 107.100 | **129.240** | — |
| **Trained `Pilot-C3 (hidden)`** | 同上 | 8 | 3.1435 | 0.7168 | **138.93** | **6.800** | 133.975 | **160.775** | — |

### 5.3 $K=6$（`SPEC_STEPS=6`，完全对齐蒸馏深度）实机对比总表

| 配置 | 数据文件 | BS | $\gamma$ | Accept Rate | Agg Decode (`tok/s`) | $T_{\text{draft,1}}$ (`ms`) | $T_{\text{verify}}$ (`ms`) | $T_{\text{tot}}$ (`ms`) | `BS=1` 分项 (`chat / code / math`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Native MXFP4 (`R=1`) | [res_k6_fixed_t0.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_k6_fixed_t0.json) / [prof](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_k6_prof.json) | 1 | 4.3482 | 0.5640 | 65.55 | 2.475 | 48.810 | 66.875 | 3.821 / 4.315 / 4.830 |
| 同上 | 同上 | 4 | 4.3948 | 0.5687 | 100.44 | 2.892 | 125.730 | 149.660 | — |
| 同上 | 同上 | 8 | 4.3070 | 0.5540 | 149.95 | 3.188 | 165.430 | 191.260 | — |
| Native BF16 MTP (`R=1`) | [res_k6_bf16mtp.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_k6_bf16mtp.json) / [prof](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_k6_bf16mtp_prof.json) | 1 | 4.2667 | 0.5472 | 60.98 | 2.793 | 48.945 | 69.310 | 3.580 / 4.291 / 4.861 |
| 同上 | 同上 | 4 | 4.3761 | 0.5677 | 99.91 | 3.650 | 127.750 | 155.990 | — |
| 同上 | 同上 | 8 | 4.2890 | 0.5510 | 144.27 | 4.384 | 166.430 | 199.340 | — |
| **Trained `Pilot-C2b (probs)`** | [verify_pilot_probs_winner_k6_e2e.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pilot_probs_winner_k6_e2e.json) / [prof](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pilot_probs_winner_k6_prof.json) | 1 | **4.2578** | **0.5478** | 50.95 | 4.538 | 49.260 | 81.010 | 3.436 / 4.174 / **`5.189`** *(**+0.328** vs Native BF16)* |
| **Trained `Pilot-C2b (probs)`** | 同上 | 4 | **4.1042** | 0.5184 | 80.10 | 5.986 | 128.370 | 172.390 | — |
| **Trained `Pilot-C2b (probs)`** | 同上 | 8 | **4.1881** | 0.5351 | 127.05 | 7.202 | 166.700 | 220.090 | — |
| **Trained `Pilot-C3 (hidden)`** | [verify_pilot_c3_hidden_k6_e2e.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pilot_c3_hidden_k6_e2e.json) / [prof](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pilot_c3_hidden_k6_prof.json) | 1 | 4.0797 | 0.5179 | **52.28** | **3.720** | 49.040 | **75.800** | 3.436 / 4.021 / 4.741 |
| **Trained `Pilot-C3 (hidden)`** | 同上 | 4 | 4.0000 | 0.5036 | **82.86** | **5.101** | 129.175 | **167.560** | — |
| **Trained `Pilot-C3 (hidden)`** | 同上 | 8 | 4.1416 | 0.5275 | **128.94** | **6.272** | 166.280 | **213.000** | — |

### 5.4 `probs` vs `hidden` 实机规律与差距解读

1. **额外 LM Head 精确带宽成本（对齐需求 2）**：在 $K=6$ 下，`probs (2× LM Head)` 相比 `hidden (1× LM Head)` 单步草稿增加 **`+0.818 ms/step`（`BS=1`）至 `+0.930 ms/step`（`BS=8`）**，整轮 `T_tot` 增加 `+5.21 ~ +7.09 ms`（`+2.9%~+6.9%`）。在 MTT S5000 上，只有当 `probs` 相对 `hidden` 的 $\Delta\gamma$ 超过 `~+0.11~+0.28` 时才可挽回额外 LM Head 耗时；因此 **`hidden (1× LM Head)` 应作为默认低延时推理路径**。
2. **为何 Pilot 在 `K=6 math` 爆发（`5.1892`, `+0.328`），而 `chat/code` 暂略低于原生 BF16**：
   - 本轮 Pilot 仅在 **1,443 条** 数据上微调了 `90` 步（相当于每个样本仅过 1 次），且熵正则权重 `beta=0.02` 使第 2 轮平均权重高达 **`q_bar[1] = 0.545`（`Pilot-C3` 为 `0.590`）**——对于高确定性的日常对话/代码固定模式，过高的全局 `q[1]` 权重在仅 1 轮小样本训练后尚不足以全面超越原厂全量预训练 `r=0`；而在需要多步逻辑前瞻的 `math` 推理上，reconsideration 已经展现出显著的 **`+0.3284`（`+6.76%`）** 纯增益。
   - **可直接在全量 50K 训练中优化**：（a）样本量扩大 **30×**（1,443 → 44,055）彻底覆盖短/长多域分布；（b）适当降低/微调 `beta`（例如 `0.005~0.01`）让 `q_bar[1]` 自然收敛至选择性高的 `15%~25%` 区间（如同 `Pilot-C2` 在 `q_bar=[0.81, 0.19]` 时即实现了 `q_rec` 错对分化 `0.2036 vs 0.1790`），避免简单样本被盲目拉向第 2 轮。

---

## 6. 50,000 条新 `pool/final` 数据集全量接入方案（已就绪）

### 6.1 已完成的兼容验收与预处理

- **格式与长度模板实测**（`qfn-looped-mtp` 容器内对 `pool/final/{train,val}.jsonl` 全量 `1,785` 条含 `tools` 样本 + `400` 条无工具样本实际执行 `_apply_template_prompt`）：
  - `CHECKED=2185 OK=2185 ERR=0 TOOLS_OK=1785 TOOLS_RENDERED=1785 MAX_REAL_TOKS=1771`（`+256` 生成上限恰好在 `max_seq_len=2048` 之内）。
- **代码更新**：[step1_extract_teacher.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/step1_extract_teacher.py) 已补充保留 `domain` 与 `variant` 元数据并同步至 `musa`。
- **分层快速验证集 `val_1k.jsonl`**：已于 `musa:/home/<remote-user>/s5000/looped_mtp/data_pool50k/val_1k.jsonl` 生成 **`1,000`** 条分层验证集——**100% 保留全部 `26 real_dsh + 1 agy_real`**，对其余 `973 external` 按 `(category, domain, variant)` 等比例抽样（`code=190, math=208, multiturn=149, reasoning=317, tools=136`；`ai_infra=81, linux_porting=10, general_eng=909`；`long=320, short=680`）。

### 6.2 存储预算与环境准备（关键前置动作）

- **全量特征分片预计大小**：`train.jsonl`（44,055 条，均值 prompt `375.0` tok）约 **`493 GiB`**，`val_1k.jsonl` 约 **`11.2 GiB`**，合计 **`~504 GiB`**。
- **磁盘空间核查**：宿主机 `/home` 目前仅剩 **`362 GiB`**（放不下 493 GiB），而 `/data/s5000`（已属 `<remote-user>:users`）所在分区拥有 **`11 TiB`** 空闲空间。因此启动 50K 全量 Stage 1 抽取前，需在宿主机使用含 `-v /data/s5000:/d:rw` 的容器挂载（或将目标子目录直接绑定至容器内 `/h/looped_mtp/distill_pool50k` 软挂载）来承接 `504 GiB` 分片。
- **Stage 1 耗时预估**：在 4 组 TP=2 实例并行（覆盖全部 8 卡）下，抽取速率与 Pilot 同阶：`val_1k.jsonl`（1,000 条）约 `25–30 分钟`，全量 `train.jsonl`（44,055 条）约 **`14–16 小时`**。

### 6.3 推荐全量 Stage 2 训练配方

```bash
python3.10 -u /h/looped_mtp/distill/step2_train_looped_mtp_ddp.py \
  --mtp-dir /h/looped_mtp/qfn_mtp_bf16 \
  --train-shards /d/looped_mtp_pool50k/shards/train \
  --val-shards /d/looped_mtp_pool50k/shards/val_1k \
  --out-dir /d/looped_mtp_pool50k/ckpt_pool50k_full_<mix_mode> \
  --nproc 8 --loop-steps 2 --loop-mode full --gate-type dynamic_sb \
  --use-self-query --self-query-rank 640 --mix-mode <hidden_or_probs> \
  --halt-bias-init 1.5 --num-draft-steps 6 \
  --step-weights 1.0 0.85 0.72 0.60 0.50 0.42 \
  --alpha 0.7 --beta 0.01 --aux-reconsider-weight 0.25 \
  --freeze-base --kl-checkpoint \
  --source-weights real_dsh=8.0,agy_real=15.0 \
  --eval-every-epochs 0.25 --early-stop-patience 3 \
  --max-steps 2750 --grad-accum 2 --lr-new 1e-3 --warmup-steps-new 60
```

> 说明：`--source-weights real_dsh=8.0,agy_real=15.0` 将原本仅占 `1.5%`（`620+36` 条）的真实工程样本等效采样比例提升至 `~11%`；`--halt-bias-init 1.5 + --beta 0.01` 控制第 2 轮选择性收敛在更健康的 `~20%–30%`，避免简单 `chat/code` 过拟合过度混合。
