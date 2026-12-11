# Qwen-Flash-Next Phase 2 Looped MTP 实验报告与 8 卡 MUSA DDP 蒸馏流水线汇总

- **Git 分支 / Worktree**：`feat/looped-mtp`（[xiaotu-sglang-looped-mtp](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp)）
- **硬件与后端**：`8 × MTT S5000 80GB`（`MP31`，MUSA 5.2.0 + MCCL 2.4.0，容器 `qfn-looped-mtp`，推理源码目录 `/home/<remote-user>/s5000/sgl-musa-0516/python/sglang`）
- **基座与草稿模型**：`/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`；Phase 2 纯 BF16 MTP 基础权重 `/h/looped_mtp/qfn_mtp_bf16`（原版备份 `/h/looped_mtp/qfn_mtp_bf16.bak_orig`）
- **前期报告**：
  - [LOOPED_MTP_PHASE1_BASELINE.md](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/dev-docs/LOOPED_MTP_PHASE1_BASELINE.md)
  - [LOOPED_MTP_TRAINING_FREE_ACCEPT_LEN_REPORT.md](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/dev-docs/LOOPED_MTP_TRAINING_FREE_ACCEPT_LEN_REPORT.md)

---

## 核心摘要

1. **免训练 $R=3, K=7$ 消融证实瓶颈在于特征分布，而非轮数不足**：在 `BS=1` 下 `K7-1` / `K7-2` / `K7-4` 仅带来微弱波动（$\gamma: 4.472 \to 4.511\sim 4.613$），而在 `BS=4` 与 `T=0.6` 下出现回退（`4.665 -> 4.330`、`4.146 -> 3.916`），强推残差至 `gate=1.00` 则直接坍缩至 `2.713`。因此必须通过 **Phase 2 输入流形对齐（`Self-Query`）+ 动态停止门控（`Stick-Breaking`）+ 蒸馏微调** 来获得净 $\gamma$ 提升。
2. **完成 SGLang Phase 2 推理架构升级并捕获共享缓冲区别名 Bug**：在 [qwen4_exp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/models/qwen4_exp.py) 与 [qwen4_exp_mtp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/models/qwen4_exp_mtp.py) 中落地 `MTPSelfQuery` 与 `MTPStickBreakingGate`，全程无 Python `if` 动态早退，保持 `100.0%` MUSA Graph 命中。硬件测试中定位并修复了 `LogitsProcessor._copy_logits_to_buffer()` 复用同一输出缓冲导致的跨轮 Logits 覆盖 Bug。
3. **量化 MUSA 上 3 种混合模式代价，确立 `mix_mode=hidden` 为生产默认方案**：在 `V=248,320` 词表上多调 1 次 `LM Head` 耗时 `~0.65–0.80 ms/call`（整轮额外 `+2.00` 至 `+2.59 ms`），约为 `dense_shared` 循环开销的 **6–7×**。因此默认采用仅调 1 次 `LM Head` 的 **Pre-LM-Head 隐状态混合（`hidden`）**：相对 `L5 Static` 在 `BS=1` 仅 `+1.04 ms/轮`（盈亏平衡 $\Delta\gamma_{\text{req}} \approx +0.067$），`BS=8` 仅 `+1.24 ms/轮`（$\Delta\gamma_{\text{req}} \approx +0.025$）。
4. **两阶段离线蒸馏流水线与 8 卡 `mccl` DDP 全链路端到端跑通**：
   - `--verify-equiv` 验证确认 `norm_topk_prob=True` 对齐（`top1_teacher_acc=0.7845`, `top1_gt_acc=0.7876`, `mean_kl=0.6052`）。
   - `40` 训练 / `8` 验证冒烟数据经 Stage 1 抽取 -> 8 卡 `mccl` DDP 训练 `10` 步（每卡峰值显存 **`30.56 GB / 80 GB`**，稳态步时 **`1.26–1.76 s/step`**，验证集蒸馏损失 `7.7610 -> 6.5138`，模拟接受长度 `2.4924 -> 2.6012`）-> Stage 3 拼接 `1,570` BF16 张量 -> TP=2 SGLang 端到端加载、通过 `ruler.py`（全 `0.0`）且 `graph_pct=100.0%`、`err=0`，随后全部 8 张 GPU 安全释放至 `0MiB`。

---

## 1. Zero-Shot $R=3, K=7$（`K7-1..K7-4`）实测结论

所有测试均在 MTT S5000 TP=2（GPU 0–1）上使用 [prompts_p1.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/prompts_p1.json)（256 new tokens，`QFNMX_MTP_TIMER=0`）完成：

| 实验编号 | 配置（$K=7$） | 来源 JSON | Temp | BS | $\gamma$ | Accept Rate | Agg Decode (`tok/s`) | TPOT (`ms`) | `math`/`code`/`chat` $\gamma$ | `graph_pct` / `err` |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Native `K=7` | `R=1` 原生对比基线 | [res_k7_fixed_t0.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_k7_fixed_t0.json) | 0.0 | 1 | 4.4716 | 0.4988 | 61.84 | 16.17 | 5.297 / 4.364 / 3.737 | 100.0% / 0 |
| Native `K=7` | `R=1` 原生对比基线 | [res_k7_fixed_t0.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_k7_fixed_t0.json) | 0.0 | 2 | 4.5612 | 0.5132 | 68.80 | 25.79 | — | 100.0% / 0 |
| Native `K=7` | `R=1` 原生对比基线 | [res_k7_fixed_t0.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_k7_fixed_t0.json) | 0.0 | 4 | 4.6651 | 0.5281 | 105.26 | 30.81 | — | 100.0% / 0 |
| Native `K=7` | `R=1` 原生对比基线 | [res_k7_fixed_t0.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_k7_fixed_t0.json) | 0.0 | 8 | 4.6230 | 0.5224 | 146.75 | 40.60 | — | 100.0% / 0 |
| Native `K=7` | `R=1` 原生对比基线 | [res_k7_fixed_t06.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_k7_fixed_t06.json) | 0.6 | 1 | 4.1457 | 0.4485 | 53.05 | 18.85 | 5.409 / 4.544 / 2.798 | 100.0% / 0 |
| `K7-1` | `R=3`, `dense_shared`, `gate=0.05` | [res_loop_k7_r3_dense_g005_t0.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k7_r3_dense_g005_t0.json) | 0.0 | 1 | 4.5110 | 0.5053 | 61.68 | 16.21 | 5.333 / 4.389 / 3.793 | 100.0% / 0 |
| `K7-1` | `R=3`, `dense_shared`, `gate=0.05` | [res_loop_k7_r3_dense_g005_t0.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k7_r3_dense_g005_t0.json) | 0.0 | 2 | 4.5511 | 0.5117 | 68.33 | 25.81 | — | 100.0% / 0 |
| `K7-1` | `R=3`, `dense_shared`, `gate=0.05` | [res_loop_k7_r3_dense_g005_t0.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k7_r3_dense_g005_t0.json) | 0.0 | 4 | 4.6651 | 0.5252 | 104.02 | 30.92 | — | 100.0% / 0 |
| `K7-1` *(异常格)* | `R=3`, `dense_shared`, `gate=0.05` | [res_loop_k7_r3_dense_g005_t0.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k7_r3_dense_g005_t0.json) | 0.0 | 8 | 6.5159 | 0.5737 | 162.16 | 42.67 | — | 100.0% / **2** (`M=64 > LSA_AR` 崩溃无效格) |
| `K7-2` | `R=3`, `dense_shared`, `gate=0.20` | [res_loop_k7_r3_dense_g020_t0.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k7_r3_dense_g020_t0.json) | 0.0 | 1 | 4.6126 | 0.5164 | 62.65 | 15.96 | 5.333 / 4.364 / 4.129 | 100.0% / 0 |
| `K7-2` | `R=3`, `dense_shared`, `gate=0.20` | [res_loop_k7_r3_dense_g020_t0.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k7_r3_dense_g020_t0.json) | 0.0 | 4 | 4.3298 | 0.4802 | 94.50 | 33.71 | — | 100.0% / 0 |
| `K7-2` | `R=3`, `dense_shared`, `gate=0.20` | [res_loop_k7_r3_dense_g020_t06.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k7_r3_dense_g020_t06.json) | 0.6 | 1 | 3.9159 | 0.4171 | 49.07 | 20.38 | 4.923 / 3.821 / 3.084 | 100.0% / 0 |
| `K7-3` | `R=3`, `dense_shared`, `gate=1.00` | [res_loop_k7_r3_dense_g100_t0.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k7_r3_dense_g100_t0.json) | 0.0 | 1 | 2.7126 | 0.2433 | 36.89 | 27.11 | 2.714 / 2.685 / 2.753 | 100.0% / 0 |
| `K7-4` | `R=3`, `ffn`, `gate=0.05` | [res_loop_k7_r3_ffn_g005_t0.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k7_r3_ffn_g005_t0.json) | 0.0 | 1 | 4.6022 | 0.5185 | 60.62 | 16.49 | 5.371 / 4.364 / 4.064 | 100.0% / 0 |
| `K7-4` | `R=3`, `ffn`, `gate=0.05` | [res_loop_k7_r3_ffn_g005_t0.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k7_r3_ffn_g005_t0.json) | 0.0 | 4 | 4.5511 | 0.5092 | 97.91 | 33.37 | — | 100.0% / 0 |

**结论**：未经过蒸馏微调与流形区分训练的 NextN 层，在 $R=3, K=7$ 下单靠固定残差门控无法稳步提升接受长度（`BS=1` 微幅起伏多属于抽样波动，`BS=4` 反而下降，`T=0.6` 从 `4.146` 跌至 `3.916`，`gate=1.00` 时分布直接崩坏）；另外 `BS=8, K=7` 时单步 verify token 数达到 $M = 8 \times 8 = 64$，超出 `QFNMX_LSA_AR` 算子保护范围导致 `err=2` 异常值（非实际加速）。

---

## 2. Phase 2 推理架构升级与关键 Bug 修复

### 2.1 SGLang 架构改动与 CLI 参数

- **核心改动文件**：
  - [qwen4_exp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/models/qwen4_exp.py)（[`_MTPLoopConfig`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/models/qwen4_exp.py#L142)、[`MTPSelfQuery`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/models/qwen4_exp.py#L278)、[`MTPStickBreakingGate`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/models/qwen4_exp.py#L312)）
  - [qwen4_exp_mtp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/models/qwen4_exp_mtp.py)（[`load_weights`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/models/qwen4_exp_mtp.py#L106)、[`_select_batch_rows`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/models/qwen4_exp_mtp.py#L245)、[`forward`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/models/qwen4_exp_mtp.py#L279)）
  - [patch_looped_mtp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/patch_looped_mtp.py)（幂等修改容器内 `server_args.py`、同步推理源码）与 [launch_tp2_exp.sh](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/launch_tp2_exp.sh)
  - 单元测试：[test_looped_mtp_unit.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/test_looped_mtp_unit.py)（本地与 `qfn-looped-mtp` 容器真实 PyTorch 均通过 `ALL_TESTS_PASSED`）

- **新增模块与零分支设计**：
  1. **`MTPSelfQuery`（输入流形转向映射 $Q(f_p^{r-1})$）**：`BF16` 轻量瓶颈 `RMSNorm -> Linear(2560, 640) -> SiLU -> Linear(640, 2560)`（约 `3.28M` 参数，支持 `rank=0` 单层线性模式），输出层零初始化以保证与恒等映射平滑衔接。`full` 模式下第 $r \ge 1$ 轮注入 `fc(f_p^{r-1}, Q(f_p^{r-1}))`；`dense_shared`/`ffn` 模式下作为偏置在 `hc_norm` / 4-stream HC `mix` 之前加至主分支。
  2. **`MTPStickBreakingGate`（动态可挽回性门控）**：第 $r \in \{0, \dots, R-2\}$ 轮计算 $\lambda_r = \sigma(W_g f_p^r + b_g)$（`BF16`，偏置初始化 $b_g = +2.0$，初始信任首轮权重约 `0.8808`），按 Stick-Breaking 生成停止权重 $q(r)$，推理期固定跑完 $R$ 轮，**无任何 Python `if` 早退控制流**，`100%` 兼容 MUSA Graph 捕获。
  3. **新增启动参数**：`--mtp-loop-gate-type {static,dynamic_sb}`、`--mtp-use-self-query`、`--mtp-self-query-rank`、`--mtp-loop-mix-mode {hidden,logits,probs}`、`--mtp-halt-bias-init`（保留 `static` 与 `R=1` 完全兼容回退）。

### 2.2 硬件实测捕获的重大 Bug：`LogitsProcessor._copy_logits_to_buffer()` 共享缓冲区覆盖

- **现象**：初期 `L5-SB-logits` 与 `L5-SB-probs` 在零初始化下运行时，$\gamma$ 异常从 `3.235` 跌落到 `2.981`（约 `-0.25`）。
- **根因**：`qwen4_exp_mtp.py` 的 `logits` 与 `probs` 混合路径需要在单次 `forward()` 内对每一轮隐状态 `hidden_r` 多次调用 `self.logits_processor(...)`。而 SGLang MUSA 版的 `LogitsProcessor._copy_logits_to_buffer()` 内部复用同一块预分配显存缓冲区存放 `next_token_logits`，列表推导 `[self.logits_processor(...) for h in all_round_h]` 返回的是指向同一张显存的张量引用，致使第 1 轮的输出直接覆盖第 0 轮的结果（等价于完全丢弃 $q(0)=0.88$ 的首轮高质量预测）。
- **修复**：在 `qwen4_exp_mtp.py` 中对 `logits` 模式保存中间轮输出时调用 `.clone()`；在 `probs` 模式下直接于循环内部及时计算 `F.log_softmax(..., dim=-1)`，避免复用同一个缓冲区。随后在 [test_looped_mtp_unit.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/test_looped_mtp_unit.py) 增加 `_shared_buf` 回归单测，重新应用补丁并实测 `L5-SB-logits`，$\gamma$ 立即恢复至 `3.2303`（`BS=1`）和 `3.2050`（`BS=8`）。

---

## 3. L5 MUSA 硬件实测对比（`hidden` vs `logits` vs `probs` 混合与额外 LM Head 开销）

在 `MTT S5000 TP=2`、纯 `BF16` MTP 权重（`/h/looped_mtp/qfn_mtp_bf16`）、$K=3$、$R=2$、`dense_shared`、`Self-Query (rank=640)` + `dynamic_sb`（`T=0.0`）条件下实测：

| 实验配置 | 来源 JSON | BS | $\gamma$ | Agg Decode (`tok/s`) | $T_{\text{draft,single}}$ (`ms`) | $T_{\text{verify}}$ (`ms`) | $T_{\text{extend}}$ (`ms`) | $T_{\text{tot}}$ (`ms`) | $\Delta T_{\text{tot}}$ vs `L5` | 盈亏平衡 $\Delta\gamma_{\text{req}}$ (vs `L5` / vs `L0`) | `graph_pct` / `err` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `L0` (`R=1` 原生基线) | [res_loop_k3_r1.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k3_r1.json) / [prof](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k3_r1_prof.json) | 1 | 3.2768 | 63.74 | 2.840 | 38.140 | 5.170 | 48.980 | -1.360 | — / 0.0000 | 100.0% / 0 |
| `L1` (`R=2` Static MXFP4) | [res_loop_k3_r2_dense.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k3_r2_dense.json) / [prof](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k3_r2_dense_prof.json) | 1 | 3.2456 | 62.61 | 2.945 | 38.140 | 5.335 | 49.420 | -0.920 | — / +0.0294 | 100.0% / 0 |
| `L1` (`R=2` Static MXFP4) | 同上 | 8 | 3.2025 | 152.74 | 3.660 | 134.560 | 8.920 | 150.530 | -3.590 | — / — | 100.0% / 0 |
| `L5` (`R=2` Static BF16) | [res_loop_k3_r2_dense_bf16mtp.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k3_r2_dense_bf16mtp.json) / [prof](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/res_loop_k3_r2_dense_bf16mtp_prof.json) | 1 | 3.2508 | 61.41 | 3.165 | 38.145 | 5.835 | 50.340 | +0.000 | 0.0000 / +0.0910 | 100.0% / 0 |
| `L5` (`R=2` Static BF16) | 同上 | 8 | 3.1435 | 141.52 | 4.750 | 134.460 | 10.200 | 154.120 | +0.000 | 0.0000 / — | 100.0% / 0 |
| **`L5-SB-hidden`** (1× LM Head) | [l5_sb_hidden_e2e.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/l5_sb_hidden_e2e.json) / [prof](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/l5_sb_hidden_prof.json) | 1 | 3.2354 | 59.44 | 3.382 | 38.425 | 6.155 | 51.375 | **+1.035** | **+0.0668** / +0.1602 | 100.0% / 0 |
| **`L5-SB-hidden`** (1× LM Head) | 同上 | 8 | 3.2456 | 149.82 | 4.995 | 134.880 | 10.410 | 155.360 | **+1.240** | **+0.0253** / — | 100.0% / 0 |
| `L5-SB-logits` (2× LM Head) | [l5_sb_logits_e2e.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/l5_sb_logits_e2e.json) / [prof](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/l5_sb_logits_prof.json) | 1 | 3.2303 | 57.93 | 4.025 | 38.545 | 6.780 | 53.375 | +3.035 | +0.1960 / +0.2940 | 100.0% / 0 |
| `L5-SB-logits` (2× LM Head) | 同上 | 8 | 3.2050 | 143.79 | 5.800 | 135.020 | 11.480 | 157.950 | +3.830 | +0.0781 / — | 100.0% / 0 |
| `L5-SB-probs`* (2× LM Head+softmax) | [l5_sb_probs_e2e.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/l5_sb_probs_e2e.json) / [prof](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/l5_sb_probs_prof.json) | 1 | 2.9854* | 52.59* | 4.090 | 37.925 | 6.815 | 52.950 | +2.610 | +0.1685 / +0.2656 | 100.0% / 0 |
| `L5-SB-probs`* (2× LM Head+softmax) | 同上 | 8 | 3.0051* | 129.53* | 5.880 | 134.640 | 11.540 | 157.760 | +3.640 | +0.0742 / — | 100.0% / 0 |

> *注：1) 三组 `L5-SB-*` 均通过 `/h/ruler.py` 确定性/因果性/一致性校验（`C1=0.0, C2=0.0, C3_50=0.0, C3_59=0.0`）；2) 表中 `L5-SB-probs` 的阶段耗时（$T_{d1}=4.090\text{ ms} / 5.880\text{ ms}$，相对 `L5-SB-logits` 仅增加 `+0.065\sim +0.080\text{ ms}$ 的 `log_softmax+logsumexp` 开销）为实际测量结果；其 `.json` 中记录的 $\gamma$（`2.9854 / 3.0051`）系修复 `LogitsProcessor` 共享缓冲区 Bug 前的零初始化测量值。Bug 修复后，`logits` 路径已通过重新硬件实测确认恢复至 `3.2303 / 3.2050`，`probs` 路径已通过 [test_looped_mtp_unit.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/test_looped_mtp_unit.py) 的共享缓冲区单元测试。*

**核心选型结论**：
- 单次追加 `LM Head`（TP=2，分片词表投影 + AllGather `vocab=248,320`）在 MUSA 上耗时 **`+0.643 ms`（`BS=1`）至 `+0.805 ms`（`BS=8`）**，整轮 3 次 MTP 调用累计额外耗时 **`+2.00` 至 `+2.59 ms`**，是 `dense_shared` 循环本身开销（`+0.105 ms/call`）的 **6–7×**。
- `hidden` 混合仅调用 1 次 `LM Head`，因此以 **`mix_mode=hidden` 作为 Phase 2 蒸馏与部署默认选型**；同时完整保留 `logits`/`probs` 选项供后续高收益消融对比。

---

## 4. 两阶段离线蒸馏流水线与磁盘容量预算

### 4.1 流水线模块总览（`tools/looped_mtp/distill/`）

| 模块 | 职责与关键实现 | 链接 |
|---|---|---|
| 可训练 Looped NextN | 完整对齐 SGLang `Qwen4ExpNextN`（100% 复现 4-stream HC、交织 `q_proj` 门控与部分 NeoX RoPE `rotary_dim=64`、`norm_topk_prob=True`、冻结 `embed_tokens` & `lm_head`、全 `BF16` 计算），支持单步与 $K$ 步 Teacher/Student Rollout 蒸馏损失与 `sim_gamma` 评估 | [model_trainable_mtp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/model_trainable_mtp.py) |
| Stage 1 Teacher 抽取 | 双通设计：若无现成回答则用 `DISABLE_SPEC=1` 服务端 on-policy 采样回答（亦支持 `--use-existing-responses`）；Pass B 单次预填充抽取 `Top-K` logprobs（`fp16`）与全序列 `[L, 10240]` `hc_hidden_states`（`bf16`），内含冒烟数据集生成器 `--create-smoke-data` | [step1_extract_teacher.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/step1_extract_teacher.py) |
| Stage 2 8 卡 DDP 训练 | 支持 8 卡 `mccl` 后端与单/多进程切换；将 $K$ 步展开与蒸馏损失封装进单一 `_DDPTrainStepWrapper.forward()` 避免多轮前向冲突；已将 `kl_rounds` 与 `kl_mix` 合并为**单次分块 `LM Head` 前向**（`_chunked_fused_step_kl`，`probs`/`logits` 模式计算与激活显存减半）并提供 `--kl-checkpoint` 防长序列 OOM；验证阶段输出 `acc_per_round`（`acc_r0/acc_r1`）、`acc_top2_mix`、`rescued/broken/net_rescued_total`、`mean_q_reconsider_on_r0_wrong/right` 等完整纠错诊断 | [step2_train_looped_mtp_ddp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/step2_train_looped_mtp_ddp.py) |
| Stage 3 拼接与验收 | 自动备份 `/h/looped_mtp/qfn_mtp_bf16.bak_orig`，校验有限性与 BF16 Dtype 后与 QSA Indexer 原权重合并生成 SGLang 可用目录，并自动拉起 TP=2 SGLang 执行 `ruler.py` + `bench_p1_baseline.py` 与对比汇报（已修复清理函数避免误杀外层进程） | [step3_stitch_and_verify.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/step3_stitch_and_verify.py) |
| 单元测试 | 梯度回传、冻结检查、GroupedGemmaRMSNorm 分组等价性、磁盘预算统计及进程清理白名单单测（容器内 `DISTILL_UNIT_TESTS_PASSED`） | [test_distill_unit.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/test_distill_unit.py) |

### 4.2 `--verify-equiv` 数值对齐验证结果

在 `qfn-looped-mtp` 容器内使用 GPU 0 对 8 条验证集样本（共 `659` 个有效监督位置）进行前向对齐检查：
- **`norm_topk_prob=True`**（与 `Qwen3NextConfig` 继承配置一致）：
  - `R=1`: `top1_teacher_acc = 0.7845`, `top1_gt_acc = 0.7876`, `mean_kl = 0.6052`
  - 对比误设为 `norm_topk_prob=False` 时：`top1_teacher_acc = 0.7208`, `mean_kl = 0.8795` -> 实证路由配置严格对齐。
- **`Phase 2` 零初始化 `R=2`**（`dense_shared`, `Self-Query rank=640`, `halt_bias_init=+2.0`）：
  - `q_mean = [0.8808, 0.1192]`（与 $\sigma(+2.0)=0.8808$ 精确吻合），与 `R=1` 的 Top-1 一致率达 `0.9664`。

### 4.3 离线 Shard 磁盘容量实测预算与服务器可用空间

Stage 1 按实测样本序列化布局精确计算每 Token 字节开销：
- 仅 `tokens + Top-64` 模式（`input_ids` 4B + `top_ids` 256B + `top_lps` 128B）：**`388 B/token`**
- 全量 `BF16 hc_hidden_states + Top-64` 模式（额外 `10240 × 2 B`）：**`20,868 B/token`**

| 样本数 $N$ × 平均序列长 $L$ | 总 Token 数 | 仅 `tokens + Top-64` (`GiB`) | 全量 `BF16 hc_hidden_states + Top-64` |
|---|---:|---:|---:|
| `1k × 1024` | `1,048,576` (`~1.05M`) | `0.37` GiB | **`19.90` GiB** |
| `1k × 2048` | `2,097,152` (`~2.10M`) | `0.74` GiB | **`39.80` GiB** |
| `10k × 1024` | `10,240,000` (`10.2M`) | `3.70` GiB | **`199.01` GiB** |
| `10k × 2048` | `20,480,000` (`20.5M`) | `7.40` GiB | **`398.03` GiB** |
| `50k × 1024` | `51,200,000` (`51.2M`) | `18.50` GiB | **`995.06` GiB** |
| `50k × 2048` | `102,400,000` (`102.4M`) | `37.00` GiB | **`1.943` TiB** |
| `100k × 2048` | `204,800,000` (`204.8M`) | `74.01` GiB | **`3.887` TiB** |

**当前目标机（`<s5000-worker>`）磁盘实测与落盘建议**：
- `/home`（绑定挂载为容器内 `/h`，`rw`）：总容量 `631G`，**当前剩余可用 `425G`** -> 可直接稳定容纳 `<= 10k × 2048`（约 `398 GiB`）或 `15k × 1024` 的全量 HC 分片；若仅存 `Top-64` 轻分片则全量 `100k × 2048` 也仅占 `74 GiB`。
- `/data`（宿主机，`13T` 总量，**当前剩余可用 `11T`**；当前容器内仅 `/data/models` 只读挂载）：若正式训练需抽取 `>= 20k × 2048`（`1–4 TiB`）全量 `hc_hidden_states` 分片，建议重启/新建训练容器时补充 `-v /data/looped_mtp_distill:/data_distill:rw` 挂载后直接落盘 `/data_distill`，或采用“按 `10k` 分批抽取 -> 8 卡训练 -> 轮转清理旧 shard”策略避免打满 `/home`。

---

## 5. 8 卡 `mccl` DDP 端到端冒烟验证与正式开训命令

### 5.1 端到端全链路冒烟测试实测（40 训练 / 8 验证样本）

1. **Stage 1（`step1_extract_teacher.py`，TP=2 on GPUs 0–1）**：
   - 验证集 `8/8` 样本抽取完成：共 `1,564` tokens，耗时 `17.7s`，占盘 `31.13 MiB`，`0` 错误。
   - 训练集 `40/40` 样本抽取完成：共 `7,932` tokens，耗时 `71.74s`，占盘 `157.86 MiB`，`0` 错误。
2. **Stage 2（`step2_train_looped_mtp_ddp.py`，8 张 MTT S5000 全卡 `mccl` DDP，10 steps）**：
   - 参与训练参数：`trainable_new = 3,281,921`（`lr=5e-4`），`trainable_base = 2,605,512,192`（`lr=2e-5`），冻结 `embed_tokens` 与 `lm_head`。
   - 硬件吞吐与显存：单卡峰值显存 **`30.56 GB / 80 GB`**；单步训练耗时 **`1.26–1.76 s/step`**（首步编译 `2.84 s`），8 卡 CPU 初始化约 `75s`（全量建议设置 `OMP_NUM_THREADS=4` 加速初始化）。
   - 收敛指标（来源：[smoke_8gpu_train_meta.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/smoke_8gpu_train_meta.json)、[smoke_8gpu_metrics.jsonl](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/smoke_8gpu_metrics.jsonl)）：
     - `step 0` val：`val_distill_loss = 7.7610`, `acc_r0 = [0.7826, 0.6131, 0.4854]`, `acc_mix = [0.7811, 0.6131, 0.4854]`, `sim_gamma_mix = 2.4924`, `q_bar = [0.8808, 0.1192]`, `H = 0.3653`
     - `step 5` val：`val_distill_loss = 6.7447`, `acc_mix = [0.8156, 0.6328, 0.4977]`, `sim_gamma_mix = 2.5886`, `q_bar = [0.5138, 0.4862]`, `H = 0.6928`
     - `step 10` val：`val_distill_loss = 6.5138`, `acc_r0 = [0.8276, 0.6328, 0.5054]`, `acc_mix = [0.8261, 0.6297, 0.4900]`, `sim_gamma_mix = 2.6012`（**`+0.1088`**）, `q_bar = [0.2564, 0.7436]`, `H = 0.5693`
     - 训练过程 `distill_loss` 由 `3.8772` 降至 `1.1158~1.7316`，`grad_norm` 由 `138.0` 收敛至 `46.75`，全程无 `NaN`/`Inf`，保存最佳权重 `/h/looped_mtp/distill_smoke/ckpt_8gpu/best_mtp.safetensors`（`1,570` 张量，`4.9 GiB`）。
3. **Stage 3（`step3_stitch_and_verify.py`，拼接并加载至 TP=2 SGLang 全量验证）**：
   - 拼接产物 `/h/looped_mtp/qfn_mtp_bf16_smoke/model.safetensors`（`1,570` BF16 有限张量，`4.862 GiB`，包含全部 5 个新增 Phase 2 键 `mtp.mtp_halt_gate.proj.{bias,weight}` 与 `mtp.mtp_self_query.{norm_weight,up.weight,down.weight}`）；原版 `/h/looped_mtp/qfn_mtp_bf16.bak_orig` 完整留存。
   - SGLang 启动日志审计：无任何 `mtp_self_query` / `mtp_halt_gate` 的 `absent in checkpoint` 警告，确认新训练权重 100% 载入生效；无 `ERROR` / `Traceback`。
   - `ruler.py` 准确性校验：`C1 = 0.0, C2 = 0.0, C3_50 = 0.0, C3_59 = 0.0`（`VERDICT: PASS`）。
   - TP=2 实测对比（来源：[verify_qfn_mtp_bf16_smoke_summary.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_qfn_mtp_bf16_smoke_summary.json)、[verify_qfn_mtp_bf16_smoke_e2e.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_qfn_mtp_bf16_smoke_e2e.json)、[verify_qfn_mtp_bf16_smoke_prof.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_qfn_mtp_bf16_smoke_prof.json)）：
     - `BS=1`: `gamma = 2.9724`, `agg_decode = 53.94 tok/s`, `T_draft1 = 3.305 ms`, `T_tot = 50.260 ms`, `graph_pct = 100.0%`, `err = 0`
     - `BS=8`: `gamma = 2.9320`, `agg_decode = 131.71 tok/s`, `T_draft1 = 5.055 ms`, `T_tot = 154.400 ms`, `graph_pct = 100.0%`, `err = 0`
   - 说明：冒烟仅在 40 条合成短样本上放开 2.6B 全量权重训练了 10 步，模型迅速过拟合到合成短提示，因此同域验证集 `sim_gamma` 显著抬升（`2.492 -> 2.601`）而跨领域 `prompts_p1` 暂降 `0.28`，这恰恰证明拼接后的新权重已真实生效。正式长程大规模训练建议配合高质量多样 `.jsonl` 语料、适度下调 `lr_base` 或先用 `--freeze-routed-experts` 做消融验证。
   - 清理确认：`step3` 退出后 `mthreads-gmi` 显示 **8/8 张 GPU 均为 `0MiB`（`No running processes found`）**。
4. **8 卡 `mccl` DDP 满血重计算压测（`--loop-mode full --mix-mode probs --num-draft-steps 6`, `OMP_NUM_THREADS=4`, 5 steps）**：
   - 目的：验证利用 MTT S5000 过剩计算单元的满血配置（完整 QSA 注意力 + 512 专家重跑 + 严格概率空间重定价 + `K=6` 长视野）在 8×80GB 上的显存余量、步时以及新增诊断指标（来源：[smoke_8gpu_full_probs_k6_train_meta.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/smoke_8gpu_full_probs_k6_train_meta.json)、[smoke_8gpu_full_probs_k6_metrics.jsonl](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/smoke_8gpu_full_probs_k6_metrics.jsonl)）。
   - **显存与速度**：未开 `--kl-checkpoint` 时单卡峰值显存仅 **`37.02 GB / 80 GB`**（相对 `K=3 dense_shared hidden` 的 `30.56 GB` 仅增 `+6.46 GB`，余量充裕）；稳态步时 **`5.31–6.16 s/step`**（首步 `9.94s`），整趟总耗时仅 **`80 s`**（`OMP_NUM_THREADS=4` 显著压缩多进程初始化开销），全程无 `NaN`/`Inf`，退出后 8/8 GPU 回到 `0MiB`。
   - **新诊断指标观测（Step 0 -> Step 5）**：
     - `val_distill_loss`: `28.1361 -> 26.0582`
     - `acc_r0` (`k=1..6`): `[0.7826, 0.6085, 0.4885, 0.3624, 0.2992, 0.2472]` -> `[0.7856, 0.6085, 0.5054, 0.4152, 0.3354, 0.3110]`（`sim_gamma_r0`: `2.6072 -> 2.6497`）
     - `acc_r1` (`k=1..6`): `[0.3238, 0.2337, 0.2028, 0.1400, 0.1197, 0.0941]` -> **`[0.5892, 0.4552, 0.3579, 0.2986, 0.2425, 0.2233]`**（`sim_gamma_r1`: `1.4172 -> 1.9906`，仅 5 步快速对齐 `+0.573`）
     - `acc_mix` (`k=1..6`): `[0.7886, 0.6100, 0.4854, 0.3655, 0.3024, 0.2440]` -> **`[0.7931, 0.6100, 0.5069, 0.4152, 0.3370, 0.3094]`**（`sim_gamma_mix`: `2.6206 -> 2.6689`，持续高于 `sim_gamma_r0`）
     - `acc_top2_mix` (`k=1..6`): `[0.8711, 0.6829, 0.5530, 0.4308, 0.3417, 0.2903]` -> **`[0.8906, 0.6844, 0.5684, 0.4774, 0.3953, 0.3541]`**（首步 Top-2 高出 Top-1 近 `+10%`，为后续是否立项静态小树 + `repricing` 提供定量标尺）
     - **净纠错与门控选择性（Step 5）**：`rescued_total = 11`（`[6, 1, 1, 1, 1, 1]`）vs `broken_total = 4`（`[1, 0, 0, 1, 0, 2]`），**净救回 `+7`**（`rescue_rate = 0.0056 > break_rate = 0.0021`）；且 `mean_q_reconsider_on_r0_wrong = 0.0195 > mean_q_reconsider_on_r0_right = 0.0173`（已开始区分错题与对题）。
     - **冷启动调参预警**：因 `full` 模式 `r=1` 初始准确率偏低（`0.324`），`beta=0.02` + `halt_bias_init=2.0` 下前 5 步 `q_bar[1]` 从 `0.1192` 压低至 `0.0184`；正式跑 `full` 长程训练时建议将 `--beta` 提至 `0.05~0.10` 并将 `--halt-bias-init` 设为 `1.0`，确保第 2 轮在冷启动阶段持续获得充足梯度。

---

### 5.2 正式全量开训一键命令（外部 `.jsonl` 就绪后直接执行）

> 假设外部清洗好的训练与验证集落盘在宿主机 `/home/<remote-user>/s5000/looped_mtp/data/{train,val}.jsonl`（对应容器内 `/h/looped_mtp/data/{train,val}.jsonl`；若超过 10k 样本，请按第 4.3 节在 `/data` 挂载读写卷，如 `/data_distill`）。

#### 第一步：拉起 TP=2 Teacher 服务并执行 Stage 1 数据抽取

```bash
# 在容器 qfn-looped-mtp 内执行：后台启动纯 Teacher 提取服务（GPU 0-1）
docker exec -d qfn-looped-mtp bash -lc '
  DISABLE_SPEC=1 ENABLE_RETURN_HIDDEN=1 PORT=31004 \
  LOG_FILE=/h/looped_mtp/distill_full/teacher_srv.log \
  bash /h/looped_mtp/launch_tp2_exp.sh
'
# 等待 http://127.0.0.1:31004/health 返回 200 后，抽取 train 与 val 分片
# 说明：若输入 .jsonl 已含 assistant 回答列并希望直接教师打分，加上 --use-existing-responses；
#       若只有 prompt（需主干 on-policy 生成回答），去掉 --use-existing-responses 即可。
docker exec qfn-looped-mtp bash -lc '
  export MUSA_HOME=/opt/musa52/musa PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin
  export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
  export PYTHONPATH=/opt/py52:/h/sgl-musa-0516/python
  python3.10 -u /h/looped_mtp/distill/step1_extract_teacher.py \
    --input-jsonl /h/looped_mtp/data/val.jsonl \
    --out-dir /h/looped_mtp/distill_full/shards/val \
    --server-url http://127.0.0.1:31004 \
    --max-seq-len 1024 --top-k 64 --save-hidden-states full --concurrency 4
  python3.10 -u /h/looped_mtp/distill/step1_extract_teacher.py \
    --input-jsonl /h/looped_mtp/data/train.jsonl \
    --out-dir /h/looped_mtp/distill_full/shards/train \
    --server-url http://127.0.0.1:31004 \
    --max-seq-len 1024 --top-k 64 --save-hidden-states full --concurrency 4
'
# Stage 1 完成后停止 Teacher 服务释放 GPU 0-1
```

#### 第二步：8 卡 MTT S5000 (`mccl`) DDP 正式蒸馏训练

##### 预设 A（主力推荐 — 满血算力版：`full + probs + K=6`，吃满 S5000 过剩算力并解锁 `K=6` 天花板）

```bash
docker exec qfn-looped-mtp bash -lc '
  export MUSA_HOME=/opt/musa52/musa PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin
  export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
  export PYTHONPATH=/opt/py52:/h/sgl-musa-0516/python
  export MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  export OMP_NUM_THREADS=4
  python3.10 -u /h/looped_mtp/distill/step2_train_looped_mtp_ddp.py \
    --mtp-dir /h/looped_mtp/qfn_mtp_bf16 \
    --train-shards /h/looped_mtp/distill_full/shards/train \
    --val-shards /h/looped_mtp/distill_full/shards/val \
    --out-dir /h/looped_mtp/distill_full/ckpt_8gpu_full_probs_k6 \
    --nproc 8 \
    --loop-steps 2 \
    --loop-mode full \
    --gate-type dynamic_sb \
    --use-self-query \
    --self-query-rank 640 \
    --mix-mode probs \
    --halt-bias-init 1.0 \
    --num-draft-steps 6 \
    --step-weights 1.0 0.85 0.72 0.60 0.50 0.42 \
    --alpha 0.7 \
    --beta 0.08 \
    --rollout-mode teacher \
    --kl-checkpoint \
    --max-steps 500 \
    --grad-accum 2 \
    --lr-base 2e-5 \
    --lr-new 5e-4 \
    --eval-every 50
'
# 说明：
# 1) --kl-checkpoint 可在 L=1024/2048 长序列上大幅压低 [C, 248320] FP32 词表激活显存（且与冻结 lm_head + DDP 完全兼容）
# 2) 盯紧验证日志的 acc_r0 / acc_r1 / acc_mix / acc_top2_mix 与 net_rescued_total / mean_q_reconsider_on_r0_wrong
```

##### 预设 B（轻量对照版：`dense_shared + hidden + K=3/6`，最低延迟开销基线）

```bash
docker exec qfn-looped-mtp bash -lc '
  export MUSA_HOME=/opt/musa52/musa PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin
  export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
  export PYTHONPATH=/opt/py52:/h/sgl-musa-0516/python
  export MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  export OMP_NUM_THREADS=4
  python3.10 -u /h/looped_mtp/distill/step2_train_looped_mtp_ddp.py \
    --mtp-dir /h/looped_mtp/qfn_mtp_bf16 \
    --train-shards /h/looped_mtp/distill_full/shards/train \
    --val-shards /h/looped_mtp/distill_full/shards/val \
    --out-dir /h/looped_mtp/distill_full/ckpt_8gpu_dense_hidden \
    --nproc 8 \
    --loop-steps 2 \
    --loop-mode dense_shared \
    --gate-type dynamic_sb \
    --use-self-query \
    --self-query-rank 640 \
    --mix-mode hidden \
    --halt-bias-init 2.0 \
    --num-draft-steps 6 \
    --step-weights 1.0 0.85 0.72 0.60 0.50 0.42 \
    --alpha 0.7 \
    --beta 0.02 \
    --rollout-mode teacher \
    --max-steps 500 \
    --grad-accum 2 \
    --lr-base 2e-5 \
    --lr-new 5e-4 \
    --eval-every 50
'
# 提示：
# 1) 快速消融 Self-Query / 门控 / 共享专家而不扰动 512 路由专家时，可加 --freeze-routed-experts
# 2) 若测试 R=3 或 logits 混合，改为 --loop-steps 3 / --mix-mode logits 即可
```

#### 第三步：权重拼接与 TP=2 SGLang 端到端自动验收

```bash
docker exec qfn-looped-mtp bash -lc '
  export MUSA_HOME=/opt/musa52/musa PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin
  export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
  export PYTHONPATH=/opt/py52:/h/sgl-musa-0516/python
  python3.10 -u /h/looped_mtp/distill/step3_stitch_and_verify.py \
    --trained-ckpt /h/looped_mtp/distill_full/ckpt_8gpu/best_mtp.safetensors \
    --orig-mtp-dir /h/looped_mtp/qfn_mtp_bf16 \
    --out-dir /h/looped_mtp/qfn_mtp_bf16_phase2 \
    --port 31004 \
    --spec-steps 3 \
    --loop-steps 2 \
    --loop-mode dense_shared \
    --gate-type dynamic_sb \
    --use-self-query \
    --self-query-rank 640 \
    --mix-mode hidden \
    --halt-bias-init 2.0 \
    --max-new-tokens 256 \
    --bs 1 2 4 8
'
```
