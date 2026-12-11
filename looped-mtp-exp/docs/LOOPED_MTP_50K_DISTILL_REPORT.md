# Qwen-Flash-Next Phase 2 Looped MTP 50K 全量蒸馏与 TP=2 实测报告

- **Git 分支 / Worktree**：`feat/looped-mtp`（[xiaotu-sglang-looped-mtp](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp)）
- **硬件与环境**：`8 × MTT S5000 80GB`（`musa` 宿主机 `2.2 TiB` RAM，`MUSA 5.2.0` + `MCCL 2.4.0`，容器 `qfn-looped-mtp-50k`，大盘存储 `/data/s5000/looped_mtp_pool50k`；TP=2 推理代码 `/home/<remote-user>/s5000/sgl-musa-0516/python/sglang`）
- **模型与 Phase 2 配置**：主干 `/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`（`117 GiB`）；原生 BF16 MTP 基座 `/h/looped_mtp/qfn_mtp_bf16`（`4.86 GiB`）；Phase 2 扩展为 `R=2, loop_mode=full, dynamic_sb, MTPSelfQuery(rank=640), halt_bias_init=1.5`，采用 **`--freeze-base` + `_FP32MasterAdamW`** 仅训练新增的 `3,281,921` 个门控与精炼参数
- **前序报告**：[LOOPED_MTP_PHASE2_DISTILL_REPORT.md](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/dev-docs/LOOPED_MTP_PHASE2_DISTILL_REPORT.md)、[LOOPED_MTP_PILOT_AB_REPORT.md](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/dev-docs/LOOPED_MTP_PILOT_AB_REPORT.md)

---

## 1. 核心摘要与关键结论

### 1.1 Tier B 高吞吐 50K 蒸馏工程成果（总抽取耗时 `2h56m`，提速 ~5 倍）

围绕 `pool/final`（`44,055` train + `1,000` 分层抽取 `val_1k`，`max_seq_len=2048, max_new_tokens=256`）在 4 组独立 TP=2 SGLang 实例（8 张 MTT S5000）上落地 4 项工程加速，将预估 14–16 小时的全量提取压缩至训练集 **`2h56m`（`10,577s`，含 `val_1k` 共 `3h01m` / `10,850s`）**，产物共计 **`436 GiB`**、临时缓存 **`tmp_hs` 清零**：

1. **`BS=128` 高并发压满 S5000 聚合吞吐**：单 TP=2 服务端以 `--concurrency 144` / `MAX_RUNNING_REQUESTS=192` 压并发，Probe 2a 实测均值并发 `101.6`（峰值 `128`）、聚合 decode 吞吐均值 `283.0 tok/s`（峰值 **`379.8 tok/s`**）、`0` 错误。
2. **Pass A / Pass B 解耦与零 JSON 传输**：Pass A 关闭隐藏态与 logprobs 快速自生成回复（`43,885 / 44,055` train，`995 / 1,000` val）；Pass B 以预填充（`max_new_tokens=1`）一次性提取最后隐状态与 Top-64 稀疏概率分布，借助自研二进制直写补丁 [patch_hs_bin.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/patch_hs_bin.py) 将 `(T, 2048)` BF16 张量直落临时文件、仅通过 `io_struct` 浮点哨兵向量传回路径指针，实测 **`PARITY_BIT_EXACT_OK`（`hc_equal=True, top_ids_equal=True, top_lps_max_diff=0.0`）** 并单条消费即删临时文件。
3. **`--logprob-prompt-tail 1` 消除冗余传输**：利用 [step1_extract_teacher.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/step1_extract_teacher.py) 末尾对齐切分逻辑，仅保留 `prompt_len - 1` 之后区间，避免长上下文无效 Top-64 Logits 复制。
4. **Stage 2 单次读盘广播 & 交错分片加载**：[step2_train_looped_mtp_ddp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/step2_train_looped_mtp_ddp.py) 与 [model_trainable_mtp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/model_trainable_mtp.py) 改用 **Rank-0 单次读取 + `mccl` `dist.broadcast`（`from_config_only` 零并发 IO）** 及 **文件级 8 卡交错分配（每卡仅加载 27/216 个分片）**，8 卡模型分发与训练数据加载总启动耗时仅约 **~33s**。
5. **权重共享与 PLE/Engram Host 表评估**：
   - Stage 1 的 4×TP=2 启动受益于 `2.2 TiB` 主机内存下的 `751 GiB` Linux Page Cache（`117 GiB` 权重实际只读物理磁盘一次）。
   - 检查 `qwen4_exp.py` 确认 MUSA 下 PLE/Engram 使用 `QFNMX_PLE_HOST_GATHER=1`（`backend="pinned"`）；鉴于宿主机尚余 `1.4 TiB` 可用内存，本次保持已验证的 `pinned` 路径以确保稳定，同时在 2.4 节给出后续多实例共享 `/dev/shm` `mmap` 只读映射方案。

### 1.2 50K 数据规模质变：Pre-LM-Head `Hidden`（1× LM Head）逆转 Pilot 劣势并反超

在仅千条级 Pilot 阶段，`Pilot-C3 Hidden` 虽然延时更低，但在离线评估上存在净挽救为负（`-261`）和门控判别力倒挂（`q_wrong=0.5677 < q_right=0.6090`），且在真实 `K=6 BS=1` 上落后 `Pilot-C2b Probs`（`4.0797 vs 4.2578`）。**扩展到 50K 池（43,868 条训练分片）后，`Pre-LM-Head Hidden` 发生全面质变**：

1. **995 条分层 `val_1k` 离线模拟（$K=6, R=2$）**：
   - **`50K-Hidden`**（`best_gamma_step=2750`）：`sim_gamma_mix` 从 `step=0` 的 `2.9878`（`sim_gamma_r0=3.0293`）一路稳升至 **`3.0661`**（较基准 `+0.0368`，较自身 `r=0` 的 `3.0494` 净增 `+0.0167`），全 6 个草稿步 **`k=0..5` 均取得正净挽救**，合计 **`net_rescued = +3,426`**（`22,134` 挽救 vs `18,708` 误改）；门控显著学会区分对错（`mean_q_reconsider_on_r0_wrong = 0.4829` vs `right = 0.4231`，`+0.0598` 差值），在离线 `sim_gamma_mix` 上反超 **`50K-Probs`**（`3.0454`、`net_rescued = +3,315`）。
2. **真实 MTT S5000 TP=2 SGLang 端到端实测**：
   - **Pilot $\to$ 50K 全面跃升**：`50K-Hidden` 在**全部 6 个 `(K, BS)` 组合**上的接受长度 $\gamma$ 均高于 `Pilot-C3 Hidden`（`K=3`: `+0.0293 / +0.0737 / +0.0540`；`K=6`: **`+0.2138`** `/ +0.0878 / +0.0380`）。
   - **关键标杆反超**：`50K-Hidden` 在 **`K=6 BS=1` 达到 `gamma = 4.2935`**，超越 `K=6 Native BF16 MTP` 基线（`4.2667`），其中 `code = 4.3146`（平 `Native MXFP4`、高于 `Native BF16` `4.2905`），**`math = 4.9231`**（同时超越 `Native BF16` `4.8608` 与 `Native MXFP4` `4.8302`）；在 **`K=3 BS=8` 达到 `gamma = 3.1975` / `141.82 tok/s`**，超越静态 BF16 基线 `L5`（`3.1435` / `141.52 tok/s`）。

### 1.3 `Hidden`（1× LM Head）vs `Probs`（2× LM Head）带宽对比定论（对齐增量要求 #2）

真实 MTT S5000 TP=2 Profiling 证实了草稿循环少执行一次 248K 词表 `LM Head` 投影的带宽红利：

- **单草稿步延时节省**：`50K-Hidden` 相比 `50K-Probs` 在 `K=3` 每步快 **`0.755–0.915 ms/step`**（整周期 `T_tot` 快 `1.895–3.040 ms`），在 `K=6` 每步快 **`0.898–1.009 ms/step`**（整周期 `T_tot` 快 **`5.805–8.350 ms`**）。
- **端到端吞吐胜率（5/6 领先）**：`50K-Hidden` 在 6 个 `(K, BS)` 实测单元中有 **5 个获得更高 `agg_decode_tps`**——尤其 `K=6 BS=1` 高出 **`+9.80%`**（`54.25 vs 49.41 tok/s`）、`K=3 BS=4` 高出 **`+9.23%`**（`90.73 vs 83.06 tok/s`）、`K=3 BS=8` 高出 `+3.64%`（`141.82 vs 136.84 tok/s`）、`K=6 BS=8` 高出 `+3.01%`（`129.22 vs 125.44 tok/s`）。
- **结论**：将 **`Pre-LM-Head 隐状态加权混合（`mix_mode="hidden"`，1× LM Head）`** 正式确立为 MTT S5000 默认推理路径；同时记录 `50K-Probs` 在大并发 `K=6`（`BS=4: 4.1881 vs 4.0878`, `BS=8: 4.2800 vs 4.1796`）及 `K=3 BS=1`（`3.2050 vs 3.1752`）上的接受率小幅优势。

### 1.4 诚实的当前局限：为何更高 $\gamma$ 下绝对 TPS 仍低于 `R=1` 原生基线？

虽然 `50K-Hidden` 已在 `K=6 BS=1` 实现高于 `Native BF16 MTP` 的接受长度（`4.2935 vs 4.2667`），且每条请求、每一步（含 `extend`）仅走动态混合，但由于当前 `sgl-musa-0516` TP=2 推理内核仍对**全部草稿步（包含本已高命中的 `k=0`）及 `extend` 阶段**无条件执行完整 BF16 `R=2` 循环：
1. **无条件双轮草稿**：`K=6 BS=1` 下 `T_draft_round` 达 `26.765 ms`（`T_draft_single = 3.729 ms` vs `Native BF16` `2.793 ms` / `Native MXFP4` `2.475 ms`），多出 `+6.435 ms`；
2. **`loop_extend=True` 开销**：`T_extend` 在 `BS=1/4/8` 上分别额外增加 `+1.755 / +3.435 / +4.605 ms`；
3. **BF16 vs MXFP4 权重带宽**：对比 `Native MXFP4` vs `Native BF16` 可见仅 MTP 权重精度就贡献 `+2.42 ~ +7.56 ms` 草稿与 `+0.83 ~ +1.58 ms` `extend` 耗时。
因此 Phase 3 只需结合 `loop_extend=False`、`k>=1` 选择性 Loop 与 MTP 量化（见第 5 节），即可直接把已验证的 $+\gamma$ 转化为端到端 TPS 净增益。

---

## 2. Stage 1：Tier B 50K 高并发无损抽取与探测验收

### 2.1 数据切分与真实分词模版兼容性

- **训练集与分层验证集**：基于 50,000 条新池（`pool/final/train.jsonl` `44,055` 条 + `pool/final/val.jsonl` `5,945` 条，`source ∈ {real_dsh, agy_real, external}`），在 `musa` 生成确定性分层 `1,000` 条 `val_1k.jsonl`，完整保留全部稀缺真实子任务样本 **`26 real_dsh + 1 agy_real`**，其余由 `973` 条 `external` 填充。
- **Chat Template 全检**：对全部 `1,785` 条含 OpenAI `tools` 样本及随机 `400` 条其他样本执行真实 `Qwen` 分词器渲染校验，结果 **`CHECKED=2185 OK=2185 ERR=0 TOOLS_RENDERED=1785 MAX_REAL_TOKS=1771`**，确保与 `max_seq_len=2048` + `max_new_tokens=256` 完全契合，且保留 `domain` 与 `variant` 元数据。

### 2.2 关键技术改造与双阶段 Probe 验证

| 验证项 | 任务配置 | 核心观测指标 | 结论 |
|---|---|---|---|
| **单元测试** | `test_distill_unit.py` | 含 `from_config_only` 广播、文件级交错切分、`logprob_prompt_tail` 对齐、二进制哨兵解码测试 | `DISTILL_UNIT_TESTS_PASSED` ✅ |
| **Probe 2a (`Pass A` 并发探测)** | `1 × TP=2` (`QFNMX_LSA_AR=0`, `MAX_RUNNING_REQUESTS=192`, `--concurrency 144`, `256` 条) | `mean_running=101.6`（`max=128`）, `mean_gen_tps=283.0 tok/s`（**`max=379.8 tok/s`**）, `255/256` in `196.76s` (`1.30 req/s`), `err_lines=0`, `POST_FREE_GPUS=8` | ✅ |
| **Probe 2b (`Pass B` 零 JSON 对齐与速度)** | `batch_result_processor.py` 打补丁 (`[-987654321.0, rows, cols, *utf8]`)，与纯 JSON 路径逐元素对比 | **`PARITY_BIT_EXACT_OK`**: `hc_equal=True`, `top_ids_equal=True`, `top_lps_max_diff=0.0`; `100/100` (`48,397` tok) in `43.65s` (`2.33 req/s`), `err=0`, `LEFTOVER_TMP_HS=0` | ✅ |

### 2.3 全量 `4 × TP=2` 并行抽取产出统计

在 4 组独立 TP=2 SGLang 实例（端口 `31104..31107`，`--nccl-port 31204..31207`，`BS=128` 并发压测）上分 Pass A / Pass B 全量完成：

| 阶段 / 分片组 | 并行规模与配置 | 实际产出 / 输入总数 | Token 统计 & 体量 | 墙钟耗时 / 速率 | 异常与清理状态 |
|---|---|---:|---:|---:|---|
| **Pass A (`val_1k`)** | `4×TP=2`, `--concurrency 144`, 禁用隐藏态与 logprobs | **`995 / 1,000`** (`99.50%`) | 归并入 `val_1k_gen.jsonl` | **`198s`** (`r0..r3`: `183.9–191.8s`, `1.30–1.36 req/s`) | 5 条超长截断过滤，`8/8` GPUs `0MiB` ✅ |
| **Pass A (`train`)** | 同上（分片 `r0..r3`: `11,014×3 + 11,013`） | **`43,885 / 44,055`** (`99.61%`) | `253 MiB` (`train_gen.jsonl`) | **`7,741s` (`2h09m`)** (`r0..r3`: `7,431.5–7,537.2s`, `1.46–1.48 req/s`) | 170 条过滤，`0` 服务端错误，`8/8` GPUs `0MiB` ✅ |
| **Pass B (`val_1k`)** | `4×TP=2`, `--enable-return-hidden-states` + `QFNMX_HS_BIN_DIR` + `--logprob-prompt-tail 1` | **`995 / 995`** (`100.00%`) | **`494,450` tok** (`avg=496.9`), **`8` 分片**, **`9.7 GiB`** | **`75s`** (`max_rank=72.0s`, `3.46–3.91 req/s`) | `n_errors = 0` ✅ |
| **Pass B (`train`)** | 同上（分片 `r0..r3`: `10,967 / 10,968 / 10,966 / 10,984`） | **`43,868 / 43,885`** (`99.96%`) | **`21,907,320` tok** (`avg=499.4`), **`216` 分片**（`54`/抽取卡 = `27`/训练卡）, **`426 GiB`** | **`2,836s` (`47.3m`)** (`max_rank=2,755.7s`, `3.98–4.11 req/s`) | `n_errors = 17` (`0.039%` 形状不对齐已自动剔除), **`tmp_hs=0`**, `FREE_GPUS=8` ✅ |
| **Stage 1 汇总** | 端到端四阶段累计 | **`43,868 train + 995 val`** | **`22.40M` tok**, **`224` 分片**, **`436 GiB`** | **训练集 `10,577s`（`2h56m`），含验证总计 `10,850s`（`3h01m`，vs ~14–16h）** | **零临时文件残留，磁盘 & GPU 全净空** ✅ |

### 2.4 权重读取与 PLE / Engram Host 表共享说明

1. **磁盘单次读取落地情况**：
   - Stage 2 DDP 已在代码层面重构为 `Rank-0` 调用 `LoopedMTPTrainerModel.from_pretrained(...)` 读盘后通过 `mccl` `dist.broadcast` 同步给其余 7 卡（Rank 1–7 仅以 `from_config_only()` 零磁盘 IO 建壳，8 卡模型分发加 `27` 分片/卡加载共 ~33s）。
   - Stage 1 的 4 组 TP=2 服务端共享同一只读权重目录 `/data/models/...`（`117 GiB`），依托宿主机 `2.2 TiB` RAM（`751 GiB` Page Cache 命中），物理磁盘仅实际读取一次。
2. **PLE / Engram Host 表共享现状与后续演进**：
   - 通过内核/模型源码排查确认，MUSA 端 `qwen4_exp.py` 强制设置 `QFNMX_PLE_HOST_GATHER=1`（`backend="pinned"` 且 `_segments is None`），每个独立 TP=2 进程都会独立分配 pinned host buffer；鉴于本次宿主机剩余 `1.4 TiB` 内存极其充裕，工程上保留该已验证的 `pinned` 路径以确保 zero-risk 稳定提取。
   - **Phase 3 多实例共享优化建议**：若需在较小内存机器上运行多 TP=2 实例，可在宿主侧预先创建 `/dev/shm/qfn_ple_ro.bin` 只读 `mmap` 映射并配合单次 `musaHostRegister(..., Portable)`，避免重复占用 pinned RAM。

---

## 3. Stage 2：8 卡 MCCL DDP 蒸馏训练对比（`50K-Hidden` vs `50K-Probs`）

### 3.1 训练超参对齐与自适应 $\beta$ 规则执行

- **共用核心配置**：`R=2, loop_mode=full, gate_type=dynamic_sb, use_self_query=True(rank=640), halt_bias_init=1.5`, `num_draft_steps=6`, `step_weights=[1.0, 0.85, 0.72, 0.60, 0.50, 0.42]`, `alpha=0.7`, `aux_reconsider_weight=0.25`, **`--freeze-base`**, `--kl-checkpoint`, `_FP32MasterAdamW(lr_new=1e-3, warmup=60)`, `grad_accum=2`, `max_steps=2750`（~1.0 Epoch）, `--source-weights real_dsh=8.0,agy_real=15.0`, `--eval-every-epochs 0.25`（每 `686` 步验证一次，`early_stop_patience=3`）。
- **自适应 $\beta$ 切换记录**：`50K-Hidden` 以 `--beta 0.01` 训毕后，其 `best_gamma`（`step=2750`）评估点 `q_bar[1] = 0.4489 > 0.40`，依据既定防门控过激惩罚规则，**`50K-Probs` 自动下调正则系数为 `--beta 0.003`**。
- **资源与耗时**：
  - `50K-Hidden`（`task-2318`）：`2,750` 步全程无早停，`WALL_S = 20,528s`（`5h42m`），峰值显存 **`36.85 GB / 80 GB`**，`EXIT_CODE=0`，`POST_FREE_GPUS=8`。
  - `50K-Probs`（`task-2352`）：`2,750` 步全程无早停，`WALL_S = 20,264s`（`5h38m`），峰值显存 **`37.63 GB / 80 GB`**，`EXIT_CODE=0`，`POST_FREE_GPUS=8`。

### 3.2 `val_1k`（995 条）全过程模拟指标演化轨迹

下表完整记录两路模型在真实自回归草稿模拟（`--rollout-mode student`, $K=6, R=2$）下的全周期验证轨迹：

#### (A) `50K-Hidden`（`mix_mode="hidden"`, $\beta=0.01$）验证轨迹

| Step (Epoch) | Val KL Loss | `sim_gamma_r0` | `sim_gamma_r1` | `sim_gamma_mix` ($\Delta$ vs `step=0`) | `acc_r0[0]` | `net_rescued` (救 / 破) | `q_bar` (`[r0, r1]`) | `q_rec` (错 vs 对) |
|---|---:|---:|---:|---|---:|---|---|---|
| `0` *(热启前)* | `30.4866` | `3.0293` | `1.4271` | `2.9878` (`-0.0415`) | `0.8434` | `-5,894` (`10,821 / 16,715`) | `[0.8176, 0.1824]` | `0.1824 vs 0.1824` |
| `686` (`0.25`) | `23.6153` | `3.0497` | **`2.7959`** | `3.0615` (`+0.0322`) | `0.8434` | `+1,525` (`20,206 / 18,681`) | `[0.5448, 0.4552]` | **`0.4942 > 0.4255`** |
| `1372` (`0.50`) | `24.2101` | `3.0327` | `2.7643` | `3.0317` (`+0.0024`) | `0.8434` | `+150` (`22,696 / 22,546`) | `[0.5047, 0.4953]` | `0.5237 > 0.4733` |
| `2058` (`0.75`, *best_kl*) | **`23.6100`** | `3.0494` | `2.7811` | `3.0624` (`+0.0331`) | `0.8434` | `+2,193` (`23,233 / 21,040`) | `[0.5101, 0.4899]` | **`0.5255 > 0.4627`** |
| `2744` (`1.00`) | `23.6956` | `3.0469` | `2.7618` | `3.0628` (`+0.0335`) | `0.8434` | `+3,254` (`22,256 / 19,002`) | `[0.5465, 0.4535]` | `0.4868 > 0.4282` |
| **`2750` (*best_gamma*)** | `23.7436` | `3.0494` | `2.7671` | **`3.0661`** (**`+0.0368`**) | **`0.8434`** | **`+3,426`** (`22,134 / 18,708`) | `[0.5511, 0.4489]` | **`0.4829 > 0.4231`** |

#### (B) `50K-Probs`（`mix_mode="probs"`, $\beta=0.003$）验证轨迹

| Step (Epoch) | Val KL Loss | `sim_gamma_r0` | `sim_gamma_r1` | `sim_gamma_mix` ($\Delta$ vs `step=0 r0`) | `acc_r0[0]` | `net_rescued` (救 / 破) | `q_bar` (`[r0, r1]`) | `q_rec` (错 vs 对) |
|---|---:|---:|---:|---|---:|---|---|---|
| `0` *(热启前)* | `27.7412` | `3.0525` | `1.4285` | `3.0497` (`-0.0028`) | `0.8434` | `-297` | `[0.8176, 0.1824]` | `0.1824 vs 0.1824` |
| `686` (`0.25`, *best_kl*) | **`23.3923`** | `3.0266` | **`2.8213`** | `3.0309` (`+0.0043` vs 自身 `r0`) | `0.8434` | `+1,642` (`23,526 / 21,884`) | `[0.4633, 0.5367]` | `0.5613 > 0.5174` |
| `1372` (`0.50`) | `23.8685` | `3.0208` | `2.7393` | `3.0238` (`+0.0030` vs 自身 `r0`) | `0.8434` | `+1,681` | `[0.5724, 0.4276]` | `0.4714 > 0.3932` |
| **`2058` (`0.75`, *best_gamma*)** | `23.6973` | `3.0343` | `2.7362` | **`3.0454`** (`+0.0111` vs 自身 `r0`) | **`0.8434`** | **`+3,315`** (`20,459 / 17,144`) | `[0.5840, 0.4160]` | **`0.4614 > 0.3809`** |
| `2744` (`1.00`) | `23.9479` | `3.0249` | `2.7123` | `3.0335` (`+0.0086` vs 自身 `r0`) | `0.8434` | `+2,822` | `[0.6059, 0.3941]` | `0.4426 > 0.3562` |
| `2750` (终点) | `24.0037` | `3.0269` | `2.7143` | `3.0364` (`+0.0095` vs 自身 `r0`) | `0.8434` | `+2,940` | `[0.6163, 0.3837]` | `0.4331 > 0.3451` |

#### (C) 最佳检查点分草稿步（`k = 0..5`）逐位诊断

| 模型 (`best_gamma`) | 指标 | `k=0` | `k=1` | `k=2` | `k=3` | `k=4` | `k=5` | 累计 / 均值 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`50K-Hidden` (`step=2750`)** | `acc_r0` | `0.8434` | `0.7001` | `0.5866` | `0.4951` | `0.4195` | `0.3577` | `sim_r0 = 3.0494` |
| | `acc_r1` | `0.7576` | `0.6709` | `0.5653` | `0.4799` | `0.4087` | `0.3494` | `sim_r1 = 2.7671` |
| | **`acc_mix`** | **`0.8457`** | **`0.7036`** | **`0.5893`** | **`0.4976`** | **`0.4222`** | **`0.3609`** | **`sim_mix = 3.0661`** |
| | `acc_top2_mix` | `0.9212` | `0.7825` | `0.6583` | `0.5584` | `0.4755` | `0.4083` | — |
| | `rescued / broken` | `3967 / 3503` (**`+464`**) | `4327 / 3608` (**`+719`**) | `4039 / 3500` (**`+539`**) | `3594 / 3075` (**`+519`**) | `3259 / 2721` (**`+538`**) | `2948 / 2301` (**`+647`**) | **`+3,426`** (`4.22% / 2.71%`) |
| **`50K-Probs` (`step=2058`)** | `acc_r0` | `0.8434` | `0.6975` | `0.5814` | `0.4885` | `0.4139` | `0.3525` | `sim_r0 = 3.0343` |
| | `acc_r1` | `0.7551` | `0.6622` | `0.5577` | `0.4717` | `0.4003` | `0.3418` | `sim_r1 = 2.7362` |
| | `acc_mix` | `0.8436` | `0.6998` | `0.5849` | `0.4923` | `0.4174` | `0.3556` | `sim_mix = 3.0454` |
| | `acc_top2_mix` | `0.9229` | `0.7826` | `0.6562` | `0.5547` | `0.4725` | `0.4037` | — |
| | `rescued / broken` | `3191 / 3160` (`+31`) | `3797 / 3332` (`+465`) | `3888 / 3161` (`+727`) | `3608 / 2829` (`+779`) | `3204 / 2510` (`+694`) | `2771 / 2152` (`+619`) | **`+3,315`** (`3.86% / 2.50%`) |

> **关键观察**：
> 1. 全部 12 次评估中 `acc_r0[0]` **严格恒等于 `0.8434`**，再次验证 `--freeze-base` 完全杜绝基座权重遗忘（`k >= 1` 的 `sim_gamma_r0` 存在微幅波动系 `--rollout-mode student` 下随混合上下文推进导致的条件分布变化）。
> 2. 与 `Pilot-C3 Hidden`（`net_rescued=-261`、`q_wrong < q_right`）形成鲜明对照，**`50K-Hidden` 在 `k=0..5` 全部六个位置净挽救均严格为正**，且 `k=0` 单步挽救 `+464` 显著高于 `50K-Probs`（`+31`）。

---

## 4. Stage 3：真实 MTT S5000 TP=2 SGLang 端到端对比（$K=3$ 与 $K=6$）

全部 4 组实测均在 `MTT S5000 GPUs 0–1 (TP=2)` 运行 [prompts_p1.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/prompts_p1.json)（`temp=0.0, max_new_tokens=256`），先经 [step3_stitch_and_verify.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/step3_stitch_and_verify.py) 将训练 `best_gamma_mtp.safetensors` 与 `/h/looped_mtp/qfn_mtp_bf16` 无缝拼接（均为 `1565 -> 1570` 张量 / **`4.862 GiB`**，严格校验 0 缺失/预期外键）。

### 4.1 正确性与系统稳定性验收清单

| 实测运行 | 拼接检查 / 日志模式 | `ruler.py` (`C1` / `C2` / `C3_50` / `C3_59`) | MUSA Graph 命中率 | 错误数 & 收尾 GPU 状态 |
|---|---|---|---|---|
| **`50K-Hidden` @ `K=3`** | `1570` 张量, 0 missing/unexpected, `mix_mode=hidden` | `0.0 / 0.0 / 0.0 / 0.0` (**PASS**) | `100.0%` (`bs=1,4,8`) | `err=0`, `FINAL_FREE_GPUS=8` ✅ |
| **`50K-Hidden` @ `K=6`** | `1570` 张量, 0 missing/unexpected, `mix_mode=hidden` | `0.0 / 0.0 / 0.0 / 0.0` (**PASS**) | `100.0%` (`bs=1,4,8`) | `err=0`, `FINAL_FREE_GPUS=8` ✅ |
| **`50K-Probs` @ `K=3`** | `1570` 张量, 0 missing/unexpected, `mix_mode=probs` | `0.0 / 0.0 / 0.0 / 0.0` (**PASS**) | `100.0%` (`bs=1,4,8`) | `err=0`, `FINAL_FREE_GPUS=8` ✅ |
| **`50K-Probs` @ `K=6`** | `1570` 张量, 0 missing/unexpected, `mix_mode=probs` | `0.0 / 0.0 / 0.0 / 0.0` (**PASS**) | `100.0%` (`bs=1,4,8`) | `err=0`, `FINAL_FREE_GPUS=8` ✅ |

### 4.2 $K=3$ 全家族横向对比（`BS = 1, 4, 8`, `temp = 0.0`）

| 模型配置 | `bs=1` $\gamma$ (rate) | `bs=1` dec (`tok/s`) | `bs=1` 分类 (`chat/code/math`) | `bs=4` $\gamma$ / dec (`tok/s`) | `bs=8` $\gamma$ / dec (`tok/s`) | `T_draft1` (`1 / 4 / 8` ms) | `T_tot` (`1 / 4 / 8` ms) |
|---|---:|---:|---|---:|---:|---:|---:|
| **`L0` ($R=1$ MXFP4)** | `3.2768` (`76.00%`) | `63.74` | `3.0296 / 3.2134 / 3.5392` | `—` | `—` | `2.840 / — / —` | `48.98 / — / —` |
| **`L1` (Static $R=2, g=0.05$)** | `3.2456` (`75.01%`) | `62.61` | `2.8764 / 3.2405 / 3.5556` | `3.2873 / 101.00` | `3.2025 / 152.74` | `2.945 / 3.385 / 3.660` | `49.42 / 121.80 / 150.53` |
| **`L5` (Static $R=2$ BF16)** | `3.2508` (`74.87%`) | `61.41` | `2.9595 / 3.1867 / 3.5556` | `—` | `3.1435 / 141.52` | `3.165 / — / 4.750` | `50.34 / — / 154.12` |
| **`Pilot-C3` (`hidden`)** | `3.1459` (`71.68%`) | `55.76` | `2.7978 / 3.1605 / 3.4133` | `3.1363 / 88.79` | `3.1435 / 138.93` | `4.125 / 5.490 / 6.800` | `54.04 / 129.24 / 160.78` |
| **`Pilot-C2b` (`probs` Winner)** | `3.1801` (`72.98%`) | `54.15` | `2.8287 / 3.1605 / 3.4909` | `3.1950 / 88.66` | `3.1532 / 136.88` | `4.770 / 6.380 / 7.705` | `55.21 / 132.76 / 164.60` |
| **`50K-Hidden`** *(推荐低延时)* | `3.1752` (`72.40%`) | **`55.99`** | **`2.9767`** `/ 3.0843 / 3.4286` | **`3.2100 / 90.73`** | **`3.1975 / 141.82`** | **`4.053 / 5.495 / 6.898`** | **`53.77 / 129.90 / 162.04`** |
| **`50K-Probs`** | **`3.2050`** (`73.66%`) | `55.12` | `2.9595 / 3.1347 / 3.4751` | `3.0386 / 83.06` | `3.1459 / 136.84` | `4.808 / 6.410 / 7.775` | `55.67 / 132.94 / 164.89` |

### 4.3 $K=6$ 长草稿视界全家族对比（`BS = 1, 4, 8`, `temp = 0.0`）

| 模型配置 | `bs=1` $\gamma$ (rate) | `bs=1` dec (`tok/s`) | `bs=1` 分类 (`chat/code/math`) | `bs=4` $\gamma$ / dec (`tok/s`) | `bs=8` $\gamma$ / dec (`tok/s`) | `T_draft1` (`1 / 4 / 8` ms) | `T_tot` (`1 / 4 / 8` ms) |
|---|---:|---:|---|---:|---:|---:|---:|
| **`Native MXFP4` ($R=1$)** | `4.3482` (`56.40%`) | `65.55` | `3.8209 / 4.3146 / 4.8302` | `4.3948 / 100.44` | `4.3070 / 149.95` | `2.475 / 2.892 / 3.188` | `66.88 / 149.66 / 191.26` |
| **`Native BF16 MTP` ($R=1$)** | `4.2667` (`54.72%`) | `60.98` | `3.5804 / 4.2905 / 4.8608` | `4.3761 / 99.91` | `4.2890 / 144.27` | `2.793 / 3.650 / 4.384` | `69.31 / 155.99 / 199.34` |
| **`Pilot-C3` (`hidden`)** | `4.0797` (`51.79%`) | `52.28` | `3.4362 / 4.0209 / 4.7407` | `4.0000 / 82.86` | `4.1416 / 128.94` | `3.720 / 5.101 / 6.272` | `75.80 / 167.56 / 213.00` |
| **`Pilot-C2b` (`probs` Winner)** | `4.2578` (`54.78%`) | `50.95` | `3.4362 / 4.1739 / 5.1892` | `4.1042 / 80.10` | `4.1881 / 127.05` | `4.538 / 5.986 / 7.202` | `81.01 / 172.39 / 220.09` |
| **`50K-Hidden`** *(反超原生 BF16)* | **`4.2935`** (`55.35%`) | **`54.25`** | **`3.5804 / 4.3146 / 4.9231`** | `4.0878 / 82.23` | `4.1796 /` **`129.22`** | **`3.729 / 5.107 / 6.399`** | **`76.01 / 166.53 / 212.79`** |
| **`50K-Probs`** | `4.1290` (`52.18%`) | `49.41` | `3.5804 / 4.0851 / 4.6545` | **`4.1881 / 82.58`** | **`4.2800`** `/ 125.44` | `4.627 / 6.116 / 7.346` | `81.82 / 174.01 / 221.14` |

### 4.4 `Hidden` vs `Probs` 分阶段毫秒拆解与 Pilot $\to$ 50K 演化分析

1. **`50K-Hidden` (1× LM Head) vs `50K-Probs` (2× LM Head) 实测延时拆解**：

| 对比组 | Batch Size | `T_draft_single` (`Hidden` vs `Probs`) | 单步节省 | `T_extend` (`Hidden` vs `Probs`) | `T_tot` (`Hidden` vs `Probs`) | 整周期节省 | `Hidden` TPS 相对变化 |
|---|---:|---|---:|---|---|---:|---:|
| **`K=3`** | `1` | `4.053 vs 4.808 ms` | **`-0.755 ms`** | `7.255 vs 8.060 ms` | `53.770 vs 55.665 ms` | **`-1.895 ms`** | **`+1.58%`** |
| **`K=3`** | `4` | `5.495 vs 6.410 ms` | **`-0.915 ms`** | `11.395 vs 12.585 ms` | `129.895 vs 132.935 ms` | **`-3.040 ms`** | **`+9.23%`** |
| **`K=3`** | `8` | `6.898 vs 7.775 ms` | **`-0.878 ms`** | `13.760 vs 15.635 ms` | `162.040 vs 164.890 ms` | **`-2.850 ms`** | **`+3.64%`** |
| **`K=6`** | `1` | `3.729 vs 4.627 ms` | **`-0.898 ms`** | `8.120 vs 9.320 ms` | `76.010 vs 81.815 ms` | **`-5.805 ms`** | **`+9.80%`** |
| **`K=6`** | `4` | `5.107 vs 6.116 ms` | **`-1.009 ms`** | `12.915 vs 14.190 ms` | `166.530 vs 174.010 ms` | **`-7.480 ms`** | `-0.42%` (`82.23 vs 82.58`) |
| **`K=6`** | `8` | `6.399 vs 7.346 ms` | **`-0.947 ms`** | `16.035 vs 18.110 ms` | `212.790 vs 221.140 ms` | **`-8.350 ms`** | **`+3.01%`** |

2. **为何 `50K-Hidden` 在扩展数据后彻底收益、而 `50K-Probs` 走势更分化？**
   - `Pre-LM-Head hidden` 必须在 2048 维隐空间中直接对 $r=0$ 与 $r=1$ 表征执行线性凸组合，高维度几何方向对齐对小样本噪声高度敏感，因此从 `1,443` 条扩展至 `43,868` 条后在全部 6 个 `(K, BS)` 上实现单调拉升（尤其 `K=6 BS=1` `gamma` **`+0.2138`**），同时 `bs=1` `chat` 类别在 `K=3`（`2.7978 -> 2.9767`）和 `K=6`（`3.4362 -> 3.5804`）均获显著增益。
   - 反观 `50K-Probs`：在 `BS=4/8 @ K=6` 仍保持较高 $\gamma$（`4.1881` 与 `4.2800`，分别较 Pilot `+0.0839` 与 `+0.0919`），但在 `BS=1 @ K=6` 较由 `Pilot-C1` 两阶段接力热启动的 `Pilot-C2b` 有所回落（`4.2578 -> 4.1290`），也印证了“单阶段固定分布自适应加权 + 自适应 $\beta=0.003$”在 `50K-Probs` 上收敛更偏向多步平均（`step=2058` 门控收缩为 `q_bar=[0.584, 0.416]`）。

---

## 5. Phase 3 演进路线图与产物索引

### 5.1 实测数据锚定的 Phase 3 加速杠杆

以实测 **`50K-Hidden` @ `K=6`** 为基座（当前 `BS=1 / 4 / 8` 的 `T_tot = 76.01 / 166.53 / 212.79 ms` vs `Native MXFP4` `66.88 / 149.66 / 191.26 ms`），Phase 3 的每项工程与模型优化均可精确对应至可回收的毫秒级瓶颈：

1. **关闭 `extend` 阶段双轮循环（`loop_extend=False`）**：实测 `T_extend` 相对 `Native BF16` 无谓多耗 **`+1.755 ms` (`BS=1`) / `+3.435 ms` (`BS=4`) / `+4.605 ms` (`BS=8`)**，可零训练代价直接回收。
2. **草稿步选择性循环（跳过 `k=0` 仅对 `k >= 1` 或 `k >= 2` 启用 `R=2`）**：验证集显示 `k=0` 仅凭 $r=0$ 已达 **`84.34%`** 命中率；跳过 `k=0`（以及高确定性区间提前截断）可直接将 `draft_round_share`（`BS=1` `35.21%`）压缩约 20–35%。
3. **Looped MTP 权重 MXFP4 / FP8 量化**：实测 `Native BF16 -> Native MXFP4` 单轮量化即可在 `K=6` 节省 **`2.42 / 4.67 / 7.56 ms`** 草稿耗时与 **`0.83 / 0.88 / 1.58 ms`** `extend` 耗时，对 `stitched_pool50k_hidden` 主干层执行 MXFP4 量化并保留 BF16 `Self-Query + Halt Gate` 是最直接的吞吐解锁路径。
4. **Round-specific LoRA（$r \ge 1$ 专属增量）**：在保持 `--freeze-base` 杜绝 $r=0$ 流形漂移的前提下，为第二轮附加轻量 LoRA，进一步抬升 `sim_gamma_r1`（当前 `2.7671` vs `r=0` `3.0494`）从而放大 `K=6` 长视界净收益。

### 5.2 关键代码与实验产物索引

- **脚本与补丁**：
  - [launch_tp2_exp.sh](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/launch_tp2_exp.sh)
  - [patch_hs_bin.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/patch_hs_bin.py)
  - [step1_extract_teacher.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/step1_extract_teacher.py)
  - [step2_train_looped_mtp_ddp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/step2_train_looped_mtp_ddp.py)
  - [step3_stitch_and_verify.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/step3_stitch_and_verify.py)
  - [model_trainable_mtp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/model_trainable_mtp.py)
  - [test_distill_unit.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/test_distill_unit.py)
- **50K 训练轨迹与验证评估（本地结果库）**：
  - `50K-Hidden`：[pool50k_full_hidden_metrics.jsonl](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/pool50k_full_hidden_metrics.jsonl)、[pool50k_full_hidden_train_meta.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/pool50k_full_hidden_train_meta.json)、[pool50k_full_hidden_best_gamma.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/pool50k_full_hidden_best_gamma.json)
  - `50K-Probs`：[pool50k_full_probs_metrics.jsonl](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/pool50k_full_probs_metrics.jsonl)、[pool50k_full_probs_train_meta.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/pool50k_full_probs_train_meta.json)、[pool50k_full_probs_best_gamma.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/pool50k_full_probs_best_gamma.json)
- **TP=2 SGLang 端到端与 Profiling 结果（本地）**：
  - `50K-Hidden` `K=3`：[e2e](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pool50k_hidden_k3_e2e.json)、[prof](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pool50k_hidden_k3_prof.json)、[summary](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pool50k_hidden_k3_summary.json)
  - `50K-Hidden` `K=6`：[e2e](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pool50k_hidden_k6_e2e.json)、[prof](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pool50k_hidden_k6_prof.json)、[summary](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pool50k_hidden_k6_summary.json)
  - `50K-Probs` `K=3`：[e2e](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pool50k_probs_k3_e2e.json)、[prof](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pool50k_probs_k3_prof.json)、[summary](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pool50k_probs_k3_summary.json)
  - `50K-Probs` `K=6`：[e2e](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pool50k_probs_k6_e2e.json)、[prof](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pool50k_probs_k6_prof.json)、[summary](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_pool50k_probs_k6_summary.json)
- **远端 `musa` Checkpoint 与分片归档**：
  - `/data/s5000/looped_mtp_pool50k/shards/{train,val_1k}`（`426G + 9.7G`）
  - `/data/s5000/looped_mtp_pool50k/ckpts/{pool50k_full_hidden,pool50k_full_probs,stitched_pool50k_hidden,stitched_pool50k_probs}`（`30G`）
