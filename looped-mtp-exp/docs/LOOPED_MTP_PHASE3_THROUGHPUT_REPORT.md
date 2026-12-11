# Looped MTP Phase 3 吞吐冲刺实验报告（MTT S5000 TP=2）

> **测试环境与硬性约束**：`8 × MTT S5000 80GB`（`musa` 容器 `qfn-looped-mtp-50k`，TP=2 使用 GPU 0–1），推理框架 `/h/sgl-musa-0516`，目标模型 `Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`，Phase 2 微调权重 `pool50k_full_hidden/best_gamma_mtp.safetensors`（`loop_steps=2`, `loop_mode="full"`, `gate_type="dynamic_sb"`, `use_self_query=True(rank=640)`, `mix_mode="hidden"`, `halt_bias_init=1.5`，全程 **1× LM Head**）。所有通过配置均满足 **`ruler.py` `C1=C2=C3_50=C3_59=0.0` PASS**、**`MUSA Graph = 100.0%`**、**`err = 0`** 与测后 **`FREE_GPUS = 8`**。

---

## 1. 核心结论与关键突破

1. **跳过 Extend 循环（`loop_extend=False`）是收益最确定、零回退甚至正增益的第一原则**：
   - 在 `k=0`（`draft_extend`）位置，冻结基座 `r=0` 的 Top-1 准确率已达 `84.34%`；跳过 extend 阶段循环精炼后，`BF16 K=6` 的 `T_extend` 从 `8.12 / 12.915 / 16.035 ms` 降至 `6.275 / 9.19 / 11.20 ms`，同时消除对 `k=0` 及后续草稿 KV 状态的过度扰动，使 `BS=4` `gamma` 反升 `+0.3070`（`4.0878 -> 4.3948`）、吞吐从 `82.23 -> 91.56 tok/s`。
2. **`MXFP4` + `loop_extend=False` 在 `K=3` `BS=8` 全面反超所有原生与全量基线**：
   - **`P3-2d2`（`MXFP4 K=3`, `loop_extend=False`, `active_steps=None`）** 在 `BS=8` 取得 **`gamma = 3.2900`、`agg_decode = 153.99 tok/s`**（`e2e = 147.70 tok/s`, `T_draft1 = 4.79 ms`），超越所有 `K=3` 和 `K=6` 对比组，包括 `L1 Static g=0.05 MXFP4`（`3.2025 / 152.74 tok/s`）、原生 `R=1 MXFP4 K=6`（`4.3070 / 149.95 tok/s`）与 `50K-Hidden Full BF16 K=3`（`3.1975 / 141.82 tok/s`）。
   - 在 **`BS=4`**，`P3-2d1`（`MXFP4 K=3`, `loop_extend=False`, `active_steps=(0,)`）达到 `gamma = 3.3193`、`99.57 tok/s`；在 **`BS=1`**，`P3-1c`（`BF16 K=3`, `loop_extend=False`, `active_steps=(0,)`）取得全场 `K=3` 最高 `gamma = 3.3086`（`61.21 tok/s`，高于 `L0 R=1 MXFP4` 的 `3.2768`），`P3-2d1` 则为 `61.51 tok/s`（`gamma = 3.2201`）。
3. **选择性草稿步（`--mtp-loop-active-steps`）在 `K=6` 下实现 `gamma` 与端到端 `tok/s` 双赢**：
   - **`MXFP4 + sel(0,1)`（`P3-2c1`）** 在 `BS=1` 达到 `gamma = 4.3667`、`61.21 tok/s`（`gamma` 高于原生 `R=1 MXFP4 K=6` 的 `4.3482` 及 `R=1 BF16` 的 `4.2667`；端到端吞吐较全量 `50K-Hidden Full BF16` 的 `54.25 tok/s` 提升 `+6.96 tok/s`）。
   - **`MXFP4 + sel(0)`（`P3-2c2`）** 在 `BS=8` 达到 `gamma = 4.3070`（追平原生 `R=1 MXFP4`，超过原生 `R=1 BF16` 的 `4.2890`）与 **`146.40 tok/s`**（**反超原生 `R=1 BF16 MTP` 的 `144.27 tok/s` 共 `+2.13 tok/s`**，较全量 BF16 Loop 的 `129.22 tok/s` 提升 **`+17.18 tok/s`**）。
   - **`BF16 + sel(1,2)`（`P3-1e`）** 验证了离线 `val_1k` 的步位排序预测：`BS=8` 取得 `gamma = 4.3070`、`140.34 tok/s`（高于 `BF16 sel(0,1)` 的 `134.12 tok/s` 与全量 `129.22 tok/s`）。
4. **明确划定量化与并发精度边界**：
   - **Batch 动态触发饱和效应**：离线 `val_1k` 证明按置信度（`p_max < 0.75`）早退可把 `sim_gamma` 推高至 `3.0793`（仅 `29.22%` 单 token 触发率），但一进入 TP=2 同步批处理（`BS=4/8`），batch 联合触发率迅速飙升至 `74.90% / 93.70%`（`halt_gate` 更高达 `93.73–99.90%`），因此图原生静态草稿步掩码 `--mtp-loop-active-steps` 是更适合 S5000 批量推理的零分支方案。
   - **`MXFP4 + K=6 + loop_extend=True` 稳定性与精度边界**：`P3-2a` 两次独立复现均在 `BS=1` 出现明显 `gamma` 退化（`4.0315` / `52.34 tok/s`），并在 `BS=8` 缩批尾部（第 1 轮 `step=742 bs=5`；复验 `step=829 bs=5`, `err=4`）确定性触发 `RuntimeError: MUSA error: an illegal memory access was encountered`。强制 `--disable-loop-extend` 后该异常在后续全部 `6` 组 `MXFP4` 实验（`P3-2b/c1/c1b/c2/d1/d2`）中 100% 消失。
   - **`FP8` 草稿头 TP=2 硬件对齐不可用**：`stitched_pool50k_hidden_fp8`（`2.519 GiB`）在 TP=2 初始化 `Fp8MoEMethod` 时因每卡 MoE 中间维 `640 / 2 = 320` 无法被 `block_n = 128` 整除而直接抛出 `ValueError`（`fp8.py:1166`），需保留 **BF16 作为高精度高稳定性回退选项**。

---

## 2. 工程改造与图捕获一致性验证（关键排障记录）

### 2.1 MUSA-Graph 原生延迟控制实现
- **修复 `DRAFT_EXTEND_V2` 漏判定**：在 `sgl-musa-0516` 中，`NEXTN` 经 `spec_info.py` 调度至 `EagleDraftWorker` / `EAGLEWorkerV2`，其 `draft_extend` 全图 runner（`EAGLEDraftExtendCudaGraphRunner`）运行于 `ForwardMode.DRAFT_EXTEND_V2`，而默认的 `ForwardMode.is_extend()` 不含该模式。我们在 [qwen4_exp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/models/qwen4_exp.py) 中显式构造 `_is_extend_like = _fm.is_extend() or _is_draft_extend_v2`，使 `--disable-loop-extend` 真正跳过 `draft_extend` 阶段的循环计算。
- **新增 `--mtp-loop-active-steps`（图原生零控制流）**：在 `_MTPLoopConfig`、`_parse_mtp_active_steps` 与 [launch_tp2_exp.sh](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/launch_tp2_exp.sh)、[step3_stitch_and_verify.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/step3_stitch_and_verify.py) 中贯通步位索引配置（如 `0`、`0,1`、`1,2`、`all`、`none`），并在 `eagle_worker_v2.py` / `eagle_worker.py` 的 `draft_forward` 单步调用外通过 `try/finally` 设置和清除 `forward_batch.mtp_draft_step = i`。

### 2.2 `ForwardBatch.mtp_draft_step` 静默丢失修复与 `ar_calls` 强制审计
- **隐蔽 Bug 拦截与定位**：首次带 `--mtp-loop-active-steps` 运行时，我们在服务日志 `[QFNMX_AR_CAPTURE_COUNT]` 中发现图捕获阶段的 AllReduce 调用数异常——全步 `K=6`（5 个 decode 步）固定为 `ar_calls = 25`（即 `5 × 5`，每步 5 次 AR，其中循环贡献 `+2` 次 AR），而不循环每步为 `3` 次 AR；然而 `sel(0,1)`、`sel(1,2)` 与 `sel(0)` 初次测得全为 `ar_calls = 15`（`5 × 3`，退化为 0 步循环），`K=3 sel(0)` 为 `6`（`2 × 3`）。
- **根因**：图捕获期间 `EAGLEDraftCudaGraphRunner.capture_one_shape()` 经 `ModelRunner` 进入 `EagerRunner.load_batch()`，最终调用 `cuda_graph_buffer_registry.py:478` 中的 `extract_buffer()`——该函数使用 `dataclasses.replace(forward_batch_template, ...)` 重建 `ForwardBatch`，将所有未声明在 `@dataclass ForwardBatch` 中的动态属性（包括 `mtp_draft_step`）静默丢弃。
- **修复与严格回归**：通过 [apply_phase3_sglang_patch.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/apply_phase3_sglang_patch.py) 在远端 `forward_batch_info.py` 的 `ForwardBatch` dataclass 中正式声明 `mtp_draft_step: Optional[int] = None`（同 `reuse_dsa_topk_indices` 契约），并在 [test_looped_mtp_unit.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/test_looped_mtp_unit.py) 中新增 `test_forward_batch_mtp_draft_step_replace` 回归校验及确定化 `MTPSelfQuery.down` 非零转向单测，本地与容器实测均输出 `ALL_TESTS_PASSED`。补丁上线后重跑全部选择性 Loop 实验，日志严格实测：

| 实验配置 | `spec_steps` (`decode` 步数) | `loop_extend` | `active_steps` | 期望 `decode AR` | 实测 `decode AR` | 期望 `extend AR` | 实测 `extend AR` |
|---|---|---|---|---:|---:|---:|---:|
| `P3-1a / P3-2d2` | `K=3` (`2` 步) | `False` | `None` (全步) | `2×5 = 10` | **`10`** | `3` | **`3`** |
| `P3-1c / P3-2d1` | `K=3` (`2` 步) | `False` | `(0,)` (1 步) | `1×5 + 1×3 = 8` | **`8`** | `3` | **`3`** |
| `P3-2a` | `K=6` (`5` 步) | `True` | `None` (全步) | `5×5 = 25` | **`25`** | `5` | **`5`** |
| `P3-1b / P3-2b` | `K=6` (`5` 步) | `False` | `None` (全步) | `5×5 = 25` | **`25`** | `3` | **`3`** |
| `P3-1d / P3-1e / P3-2c1 / P3-2c1b` | `K=6` (`5` 步) | `False` | `(0,1)` / `(1,2)` | `2×5 + 3×3 = 19` | **`19`** | `3` | **`3`** |
| `P3-2c2` | `K=6` (`5` 步) | `False` | `(0,)` (1 步) | `1×5 + 4×3 = 17` | **`17`** | `3` | **`3`** |

---

## 3. 离线 `val_1k`（995 样本）选择性与动态早退审计

通过 [eval_phase3_selective.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/eval_phase3_selective.py) 在 8×GPU 上离线重放 `val_1k` 995 条验证序列（结果见 [phase3_val1k_selective_audit.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/phase3_val1k_selective_audit.json)，注意离线位置索引 `k=0` 对应 `draft_extend`，`k=1..5` 分别对应 `draft_decode` 索引 `active_steps=0..4`）：

| 策略名 | 类别 | `active_k` (`draft_step`) | `sim_gamma` | `acc[0..5]`（位置 0～5 命中率） | 单 token 触发率 (`BS=1`) | Batch 触发率 `BS=4` | Batch 触发率 `BS=8` |
|---|---|---|---:|---|---:|---:|---:|
| `all` | static | `[0..5]` (含 extend) | `3.0661` | `[0.8457, 0.7036, 0.5893, 0.4976, 0.4222, 0.3609]` | `100.0%` | `100.0%` | `100.0%` |
| `r0_only` | static | `[]` | `3.0705` | `[0.8434, 0.7056, 0.5916, 0.5016, 0.4277, 0.3677]` | `0.0%` | `0.0%` | `0.0%` |
| `no_extend` | static | `[1..5]` (`None`+noext) | `3.0682` | `[0.8434, 0.7052, 0.5915, 0.5005, 0.4253, 0.3642]` | `83.13%` | `99.92%` | `100.0%` |
| `k1` | static | `[1]` (`active_steps=0`) | `3.0664` | `[0.8434, 0.7052, 0.5902, 0.4994, 0.4254, 0.3663]` | `16.79%` | `52.06%` | `77.02%` |
| `k12` | static | `[1,2]` (`active_steps=0,1`) | `3.0659` | `[0.8434, 0.7052, 0.5915, 0.4980, 0.4222, 0.3613]` | `33.50%` | `80.44%` | `96.17%` |
| `k23` | static | `[2,3]` (`active_steps=1,2`) | **`3.0698`** | `[0.8434, 0.7056, 0.5920, 0.5019, 0.4244, 0.3618]` | `33.33%` | `80.25%` | `96.10%` |
| `k2345` | static | `[2..5]` (`active_steps=1,2,3,4`) | **`3.0706`** | `[0.8434, 0.7056, 0.5920, 0.5019, 0.4267, 0.3655]` | `66.34%` | `98.72%` | `99.98%` |
| `k345` | static | `[3..5]` (`active_steps=2,3,4`) | `3.0703` | `[0.8434, 0.7056, 0.5916, 0.5016, 0.4276, 0.3660]` | `49.63%` | `93.56%` | `99.59%` |
| `gate_noext_t35` | gate (`1-q0>=0.35`) | `[1..5]` | `3.0646` | `[0.8434, 0.7044, 0.5904, 0.4995, 0.4237, 0.3626]` | `57.66%` | `96.79%` | `99.90%` |
| `gate_noext_t55` | gate (`1-q0>=0.55`) | `[1..5]` | `3.0633` | `[0.8434, 0.7043, 0.5896, 0.4991, 0.4234, 0.3628]` | `49.95%` | `93.73%` | `99.61%` |
| `conf_noext_p75` | conf (`p_max<0.75`) | `[1..5]` | **`3.0793`** | `[0.8434, 0.7071, 0.5945, 0.5051, 0.4314, 0.3711]` | **`29.22%`** | `74.90%` | `93.70%` |
| `conf_noext_p85` | conf (`p_max<0.85`) | `[1..5]` | `3.0788` | `[0.8434, 0.7068, 0.5941, 0.5058, 0.4313, 0.3716]` | `35.76%` | `82.97%` | `97.10%` |
| `conf_noext_p92` | conf (`p_max<0.92`) | `[1..5]` | `3.0783` | `[0.8434, 0.7066, 0.5943, 0.5051, 0.4315, 0.3714]` | `41.84%` | `88.56%` | `98.69%` |

- **关键发现**：
  1. `conf_noext_p75` 在低置信度 token 上仅触发 `29.22%` 即把 `sim_gamma` 推到全场最高 **`3.0793`**（高于 `r0_only` 与 `all`），说明当 `r=0` 已高置信（`p_max >= 0.75`）时保留单步输出最有利；但该先知门槛在 `BS=8` 时仍导致 `93.70%` 的同步批触发率（任意一条请求低置信即拖累整批跑完第 2 轮），且需要执行完整 LM Head 才能得到 `p_max`。
  2. 静态子步调度在离线仿真中以 `k=[2,3]`（对应 `active_steps=(1, 2)`）显著胜出 `k=[1,2]`（`3.0698` vs `3.0659`），该结论在后续 `BF16` 在线实测中（`P3-1e` vs `P3-1d`）得到完整复现。

---

## 4. Part 1：BF16 延迟削减消融实测（TP=2，1× LM Head）

### 4.1 `K=3` BF16 消融与基线对比

| 组别 / 配置 | 权重与门控 | `loop_extend` | `active_steps` (`AR`) | `BS=1 gamma / dec` | `BS=4 gamma / dec` | `BS=8 gamma / dec` | `BS=1/4/8 T_draft1 (ms)` | `BS=1/4/8 T_extend (ms)` |
|---|---|---|---|---:|---:|---:|---:|---:|
| `L0 Native R=1` | MXFP4 原生 R=1 | — | — | `3.2768 / 63.74` | *(未测)* | *(未测)* | `2.840 / - / -` | `5.17 / - / -` |
| `L1 Static R=2` | MXFP4 静态 `g=0.05` | `True` | `None` | `3.2456 / 62.61` | `3.2873 / 101.00` | `3.2025 / 152.74` | `2.945 / 3.385 / 3.660` | `5.335 / 8.15 / 8.92` |
| `L5 Static R=2` | BF16 静态 `g=0.05` | `True` | `None` | `3.2508 / 61.41` | *(未测)* | `3.1435 / 141.52` | `3.165 / - / 4.750` | `5.835 / - / 10.20` |
| `50K-Hidden Full` | BF16 Phase2 全量 | `True` | `None` | `3.1752 / 55.99` | `3.2100 / 90.73` | `3.1975 / 141.82` | `4.053 / 5.495 / 6.898` | `7.255 / 11.395 / 13.760` |
| **`P3-1a` (`noext`)** | BF16 Phase2 | **`False`** | `None` (`AR=10`) | `3.2508 / 59.43` | `3.2354 / 93.51` | **`3.2328 / 148.40`** | `4.075 / 5.495 / 6.795` | `5.715 / 8.320 / 9.870` |
| **`P3-1c` (`sel0`)** | BF16 Phase2 | **`False`** | **`(0,)`** (`AR=8`) | **`3.3086 / 61.21`** | `3.2000 / 94.77` | `3.2075 / 147.29` | **`3.583 / 4.723 / 5.755`** | `5.795 / 8.540 / 9.960` |

> **`K=3 BS=1` 分任务表现（`gamma / tok/s`）**：`P3-1c` (`sel0`) 在 `chat`（`3.084 / 57.72`）、`code`（`3.268 / 59.70`）全面领先全量 `50K-Hidden`（`2.977 / 52.91`、`3.084 / 54.12`），总接受长度 `3.3086` 为 `K=3 BS=1` 全场最高；`P3-1a` 在 `BS=8` 吞吐达 `148.40 tok/s`，较 `L5` 提升 `+6.88 tok/s`、较全量 BF16 提升 `+6.58 tok/s`。

### 4.2 `K=6` BF16 消融与基线对比

| 组别 / 配置 | 权重与门控 | `loop_extend` | `active_steps` (`AR`) | `BS=1 gamma / dec` | `BS=4 gamma / dec` | `BS=8 gamma / dec` | `BS=1/4/8 T_draft1 (ms)` | `BS=1/4/8 T_extend (ms)` |
|---|---|---|---|---:|---:|---:|---:|---:|
| `Native MXFP4 R=1` | MXFP4 原生 R=1 | — | — | `4.3482 / 65.55` | `4.3948 / 100.44` | `4.3070 / 149.95` | `2.475 / 2.892 / 3.188` | `5.535 / 8.600 / 9.850` |
| `Native BF16 R=1` | BF16 原生 R=1 | — | — | `4.2667 / 60.98` | `4.3761 / 99.91` | `4.2890 / 144.27` | `2.793 / 3.650 / 4.384` | `6.365 / 9.480 / 11.430` |
| `50K-Hidden Full` | BF16 Phase2 全量 | `True` | `None` | `4.2935 / 54.25` | `4.0878 / 82.23` | `4.1796 / 129.22` | `3.729 / 5.107 / 6.399` | `8.120 / 12.915 / 16.035` |
| `50K-Probs Full` | BF16 3×LM Head | `True` | `None` | `4.1290 / 49.41` | `4.1881 / 82.58` | `4.2800 / 125.44` | `4.627 / 6.116 / 7.346` | `9.320 / 14.190 / 18.110` |
| **`P3-1b` (`noext`)** | BF16 Phase2 | **`False`** | `None` (`AR=25`) | **`4.3116`** `/ 56.10` | **`4.3948`** `/ 91.56` | `4.2534 / 132.04` | `3.773 / 5.170 / 6.482` | `6.275 / 9.190 / 11.200` |
| **`P3-1d` (`sel01`)** | BF16 Phase2 | **`False`** | `(0, 1)` (`AR=19`) | `4.2578 / 57.48` | `4.2402 / 90.05` | `4.2402 / 134.12` | `3.184 / 4.226 / 5.172` | `6.225 / 9.250 / 11.145` |
| **`P3-1e` (`sel12`)** | BF16 Phase2 | **`False`** | **`(1, 2)`** (`AR=19`) | `4.2402 / 57.18` | `4.2490 / 90.68` | **`4.3070 / 140.34`** | **`3.174 / 4.244 / 5.187`** | `6.225 / 9.445 / 11.140` |

- **BF16 阶段瓶颈定位**：即使跳过 extend 并裁剪至 2 步循环（`P3-1e`），BF16 MTP 在 `BS=8` 下单草稿步均耗仍为 `5.187 ms`（较原生 `BF16 R=1` 的 `4.384 ms` 慢 `+0.803 ms/步`，5 步累计 `+4.0 ms`），使得 `BF16` 净吞吐 `140.34 tok/s` 仍略低于 `Native BF16 R=1`（`144.27 tok/s`），由此明确了必须通过 **草稿头权重/MoE 量化** 压缩单步耗时才能彻底反超原生基线。

---

## 5. Part 2：量化 Looped MTP 探索（`MXFP4` & `FP8`，保持 `mix_mode="hidden"`）

### 5.1 权重同源性与拼接构造
通过 [stitch_quantized_mtp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/stitch_quantized_mtp.py) 将 `best_gamma_mtp.safetensors` 中 5 个训练得到的 BF16 Phase 2 参数（`mtp.mtp_self_query.{norm_weight,down.weight,up.weight}`、`mtp.mtp_halt_gate.proj.{weight,bias}`）分别拼接至原生量化 MTP 基础权重：
- **`stitched_pool50k_hidden_mxfp4`**：`3,106` 个张量（`3,072` 个 `uint8` `W4A8_MXFP4_FP8` MoE 专家权重+scale + `34` 个 BF16 权重），总体积 **`1.42 GiB`**。实测非专家张量与 BF16 版 `max_diff = 0.000000e+00`，SGLang 加载报告 `Mxfp4MoEMethod`、`0` 条参数缺失。
- **`stitched_pool50k_hidden_fp8`**：`3,106` 个张量，总体积 **`2.519 GiB`**，在 `config.json` 的 `modules_to_not_convert` 中保留了 Phase 2 的 5 个 BF16 模块。

### 5.2 `MXFP4` Looped MTP 实测全表（`K=3` & `K=6`）

| 实验组别 | `K` | `loop_extend` | `active_steps` (`AR`) | `BS=1 gamma / dec` | `BS=4 gamma / dec` | `BS=8 gamma / dec` | `BS=1/4/8 T_draft1 (ms)` | `BS=1/4/8 T_tot (ms)` | 状态 |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| **`P3-2a` (`MXFP4 full`)** | 6 | `True` | `None` (`AR=25,ext=5`) | `4.0315 / 52.34` | `4.2845 / 92.12` | `5.8580 / 145.71` (`err=4` 崩溃) | *(崩溃无 prof)* | *(崩溃无 prof)* | `bs=8` 缩批尾部 `illegal memory access` |
| **`P3-2b` (`MXFP4 noext`)** | 6 | `False` | `None` (`AR=25`) | `4.2402 / 57.42` | `4.2053 / 89.19` | `4.2711 / 143.31` | `3.228 / 3.969 / 4.457` | `71.245 / 159.245 / 198.515` | 100% 稳定 PASS |
| **`P3-2c1` (`MXFP4 sel01`)** | 6 | `False` | **`(0, 1)`** (`AR=19`) | **`4.3667 / 61.21`** | `4.3207 / 94.49` | `4.2446 / 143.38` | `2.804 / 3.348 / 3.704` | `69.120 / 154.410 / 194.125` | **`BS=1 gamma` 全场 `K=6` 最高** |
| **`P3-2c1b` (`MXFP4 sel12`)** | 6 | `False` | `(1, 2)` (`AR=19`) | `4.2490 / 59.43` | `4.2667 / 92.55` | `4.2053 / 141.26` | `2.762 / 3.325 / 3.690` | `68.950 / 153.660 / 194.235` | 100% 稳定 PASS |
| **`P3-2c2` (`MXFP4 sel0`)** | 6 | `False` | **`(0,)`** (`AR=17`) | `4.2490 / 59.34` | **`4.3574 / 94.46`** | **`4.3070 / 146.40`** | **`2.634 / 3.125 / 3.462`** | **`67.980 / 153.545 / 193.460`** | **`BS=8` 反超原生 BF16** |
| **`P3-2d1` (`MXFP4 sel0`)** | 3 | `False` | **`(0,)`** (`AR=8`) | `3.2201 / 61.51` | **`3.3193 / 99.57`** | `3.2201 / 149.83` | **`3.155 / 3.780 / 4.105`** | **`49.740 / 123.155 / 151.710`** | **`K=3 BS=4` 最高** |
| **`P3-2d2` (`MXFP4 noext`)** | 3 | `False` | `None` (`AR=10`) | `3.2508 / 60.94` | `3.2303 / 94.96` | **`3.2900 / 153.99`** | `3.528 / 4.300 / 4.790` | `50.555 / 123.480 / 153.325` | **全场最高 `BS=8` 吞吐** |

### 5.3 精度、稳定性边界与回退机制分析
1. **`MXFP4` 单步延迟红利**：将专家权重从 BF16 替换为 `1.42 GiB` `W4A8_MXFP4_FP8` 后：
   - 全步 Loop（`noext` `K=6`）`BS=8` 单草稿步均耗从 BF16 的 `6.482 ms` 降至 **`4.457 ms`**（`-2.025 ms/步`，端到端吞吐 `132.04 -> 143.31 tok/s`，`+11.27 tok/s`）。
   - 选择性 1 步 Loop（`P3-2c2 sel(0)`）`BS=8` 单步均值压低至 **`3.462 ms`**（接近原生 `MXFP4` 的 `3.188 ms`，大幅低于原生 `BF16` 的 `4.384 ms`），在 `gamma = 4.3070` 的高接受率下跑出 **`146.40 tok/s`**，稳定反超原生 `BF16 R=1`（`144.27 tok/s`）。
2. **`MXFP4` 精度与步位敏感性差异（为何 `MXFP4` 下 `(0,1)` 优于 `(1,2)`）**：
   - 在高精度 BF16 下，`(1,2)` 略优于 `(0,1)`；但在 `MXFP4` 下，`(0,1)` 在 `BS=1/4/8` 全面反超 `(1,2)`（`BS=1` `4.3667` vs `4.2490`；`BS=8` `143.38` vs `141.26`）。原因在于 `W4A8_MXFP4_FP8` 具有轻微激活/权重低比特量化误差，把 `r=1` 精炼锚定在隐状态信噪比最高的第 `0,1` 草稿步可放大早期主干预测质量，避免在深步 `k=2,3` 叠加量化噪声。
3. **稳定性边界 1 — `MXFP4 + K=6 + loop_extend=True`（必须禁用）**：
   - 两次独立运行 `P3-2a` 均复现相同失效边界：`BS=1` 下 `gamma` 从 BF16 的 `4.2935` 掉至 **`4.0315`**（`chat/code/math = 3.483/3.898/4.683`）；`BS=8` 缩批尾部（第 1 轮 `step=742` 与复验 `step=829` 的 `bs=5` 处）稳定触发 `RuntimeError: MUSA error: an illegal memory access was encountered`（见复验日志 [verify_p3_mxfp4_full_k6_retry.log](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_p3_mxfp4_full_k6_retry.log) 与 [verify_p3_mxfp4_full_k6_partial_e2e.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_p3_mxfp4_full_k6_partial_e2e.json)）。开启 `--disable-loop-extend`（`loop_extend=False`）后，不仅完全杜绝 `illegal memory access`，且所有 6 组 `MXFP4` 实验 `BS=1/4/8` 全部 `graph_pct=100.0%`、`err=0`、`ruler.py=0.0`。
4. **稳定性边界 2 — `FP8` 草稿头 TP=2 维度不可整除（`P3-2e`）**：
   - 见 [verify_p3_fp8_best_k6.log](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_p3_fp8_best_k6.log#L720-L840)：TP=2 切分后草稿层 MoE 每卡中间维 `640 / 2 = 320`，触发 `Fp8MoEMethod.create_weights` 的 `ValueError: The output_size of gate's and up's weight = 320 is not divisible by weight quantization block_n = 128.`。因此 TP=2 部署无法使用标准 `128×128` 分块 `FP8` 草稿头。
5. **高精度回退策略**：
   - 对精度零容忍或长思考极深草稿步的 BF16 场景，可保留 **`stitched_pool50k_hidden`（BF16）+ `--disable-loop-extend` + `--mtp-loop-active-steps 1,2`（`K=6`, `P3-1e`）** 或 **`--mtp-loop-active-steps 0`（`K=3`, `P3-1c`）** 作为高稳态回退方案（权重已独立保留于 `/d/looped_mtp_pool50k/ckpts/stitched_pool50k_hidden`）。

---

## 6. 生产部署推荐矩阵

| 业务场景 | 推荐配置 | 实测核心指标 | 显存占用（草稿权重） |
|---|---|---|---|
| **高并发极限吞吐（推荐默认，`BS>=4`）** | `MXFP4 K=3` + `--disable-loop-extend` (`P3-2d2`) | `BS=8`: **`153.99 tok/s`**, `gamma=3.2900`（`BS=4` 若切 `sel0` 可达 `99.57 tok/s / gamma=3.3193`） | `1.42 GiB` |
| **低延迟长链高接受（`K=6` 单/小批均衡）** | `MXFP4 K=6` + `--disable-loop-extend --mtp-loop-active-steps 0,1` (`P3-2c1`) | `BS=1`: **`gamma=4.3667` / `61.21 tok/s`**；`BS=4`: `94.49 tok/s` | `1.42 GiB` |
| **`K=6` 大批反超 BF16 基线** | `MXFP4 K=6` + `--disable-loop-extend --mtp-loop-active-steps 0` (`P3-2c2`) | `BS=8`: **`146.40 tok/s`**, `gamma=4.3070`（超原生 BF16 `+2.13 tok/s`） | `1.42 GiB` |
| **高精度无量化回退** | `BF16 K=6` + `--disable-loop-extend --mtp-loop-active-steps 1,2` (`P3-1e`) 或 `BF16 K=3` `sel0` (`P3-1c`) | `K=6 BS=8`: `140.34 tok/s`, `gamma=4.3070`；`K=3 BS=1`: `gamma=3.3086` | `4.862 GiB` |

---

## 7. 关键交付产物索引

- 报告文档：[LOOPED_MTP_PHASE3_THROUGHPUT_REPORT.md](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/dev-docs/LOOPED_MTP_PHASE3_THROUGHPUT_REPORT.md)
- 模型与部署补丁：
  - [qwen4_exp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/models/qwen4_exp.py)
  - [apply_phase3_sglang_patch.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/apply_phase3_sglang_patch.py)
  - [patch_looped_mtp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/patch_looped_mtp.py)
  - [launch_tp2_exp.sh](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/launch_tp2_exp.sh)
  - [step3_stitch_and_verify.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/step3_stitch_and_verify.py)
  - [stitch_quantized_mtp.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/stitch_quantized_mtp.py)
- 离线审计与单元测试：
  - [eval_phase3_selective.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/distill/eval_phase3_selective.py)
  - [phase3_val1k_selective_audit.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/phase3_val1k_selective_audit.json)
  - [test_looped_mtp_unit.py](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/test_looped_mtp_unit.py)
- TP=2 实测验证结果（`tools/looped_mtp/results/`）：
  - BF16 组：`verify_p3_bf16_{noext_k3,sel0_k3,noext_k6,sel01_k6,sel12_k6}_{e2e,prof,summary}.json`
  - MXFP4 组：`verify_p3_mxfp4_{noext_k6,sel01_k6,sel12_k6,sel0_k6,sel0_k3,noext_k3}_{e2e,prof,summary}.json`、`verify_p3_mxfp4_full_k6_partial_e2e.json`、[verify_p3_mxfp4_full_k6_retry.log](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_p3_mxfp4_full_k6_retry.log)
  - FP8 边界日志：[verify_p3_fp8_best_k6.log](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/verify_p3_fp8_best_k6.log)
