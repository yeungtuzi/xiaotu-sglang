# 试验归档报告：qfn-looped-mtp试验-循环本身无收益

- **归档标记（Archive Tag）**：`qfn-looped-mtp试验-循环本身无收益`
- **归档日期**：`2026-12-10`
- **目标模型**：`Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`（`Qwen4ExpForConditionalGeneration`，48 层，512 专家 `topk=10`，词表 `V=248,320`，原生单层 QSA+MoE MTP）
- **验证硬件 / 引擎**：`MTT S5000 TP=2`（`MP31`，MUSA 5.2.0 + SGLang `sgl-musa-0516`），`K=6`，`mix_mode="hidden"`，`100.0%` MUSA Graph

---

## 1. 最终归档结论

1. **核心否定结论（`qfn-looped-mtp试验-循环本身无收益`）**：
   - 在 `Qwen3.8-Flash-Next`（QFN）架构与当前 `S5000 + QSA` 推理栈下，**多轮循环（Looped MTP，`R=2`）本身没有净吞吐收益**，不建议将任何 `R >= 2` 循环推理逻辑合入生产分支。
   - Stage B（Zero-Cliff `dense_heavy_ffn 8192×1`）虽然在 `val_1k` 的后段草稿步 `k=2..6` 净救回 `+90` 个 token，并使 `BS=1` 下 `code` 类接受长度从 `4.2993` 涨至 `4.5659`（`+0.2666`），但在首草稿步 `k=1` 上净打坏 `-59` 个 token（`val_1k` 总净增益仅 `+31`），同时带来 **`+0.337 ms`（BS=1）至 `+0.468 ms`（BS=8）** 的固定草稿延迟，导致在留出集 `prompts_val64_short.json` 上整体 `gamma` 与端到端 `tok/s` 均弱于单轮方案。
2. **实际可上线胜出资产**：
   - 真正产生稳定加速的来自 **Stage A：50K On-Policy 全参解冻蒸馏（`R=1`）+ W4A8_MXFP4 重量化**（远端权重：`/home/<remote-user>/s5000/looped_mtp/qfn_mtp_p4_50k_r1_mxfp4`）。
   - 该权重**无需 Looped MTP 补丁**，可直接 drop-in 替换原生 `mtp.*` 权重，在 64 条留出集上全胜原生基线：**`BS=1` 接受长度 `3.9625 → 4.1397`（Decode `+4.01%~4.35%`），`BS=8` 接受长度 `4.2428 → 4.3613`（Decode/E2E `+1.12%`）**。

---

## 2. 训练、量化与 MUSA 硬件实测数据归档

### 2.1 两阶段 50K 蒸馏与 MXFP4 量化保真度

| 阶段 | 训练规模与核心参数 | `val_1k`（995 条）最优验证表现 | MXFP4 量化体积与余弦精度 |
| --- | --- | --- | --- |
| **Stage A** (`p4_50k_r1_unfreeze`) | Full-50K（43,868 训练 / 216 shards），全参解冻 `R=1`，`2h18m10s`，峰值显存 `42.88 GB` | `best_gamma_step=2742`: `sim_gamma_r0`: `3.6475 → 3.7299`（`loss: 13.4419 → 9.2735`），`acc_r0=[0.9034, 0.7987, 0.7074, 0.6297, 0.5636, 0.5075]` | `1.4142 GiB`（BF16 `4.856 GiB`）；1536 路由专家投影 `cos_min=0.991486`, `cos_mean=0.992813`, `rel_err_mean=0.119755`, `rel_err_max=0.130552` |
| **Stage B** (`p4_50k_r2_dhffn8192_s2`) | 由 Stage A 初始化，冻结 base，Zero-Cliff `dense_heavy_ffn 8192×1`（`66,196,481` 新增参数），early stop @ `step=1828`，`1h9m20s`，`25.24 GB` | `best_gamma_step=457`: `sim_gamma_mix=3.7329`（`r0=3.7335`, `r1=3.7253`），`q_bar=[0.7121, 0.2879]`，`net_rescued_total=+31`（`2492 - 2461`：`k=1` `-59`, `k=2..6` `+90`） | `1.5375 GiB`（BF16 `4.979 GiB`）；37 个非专家 BF16 张量；权重与 scale 审计 `nan=0, inf=0, max_abs=14.19, scale=[118,125]` |

- PyTorch `val_1k[0]`（200 条）Dequant 检验：`NATIVE_BF16 3.6809 (13.2051)` → `50K_R1_BF16 3.7641 (9.0201)` → `50K_R1_MXFP4_DQ 3.7493 (9.0372)`。

### 2.2 留出集 `prompts_val64_short.json` 实测对照（`K=6`, `total_seq < 512`）

**BS=1（前 32 条）**

| 配置 | 来源 JSON | `gamma` | Accept Rate | Decode (`tok/s`) | E2E (`tok/s`) | W/T/L vs Native | Real / Ext `gamma` | Graph% / Err |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Native Atomic (ref) | [val64_native_val64s_atomic.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/val64_native_val64s_atomic.json) | 3.9625 | 0.4980 | 58.83 | 54.74 | — | 3.2057 / 4.2453 | 100.0% / 0 |
| Native Stream | [val64_native_val64s.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/val64_native_val64s.json) | 3.9625 | 0.4980 | 58.84 | 54.75 | 0W/32T/0L | 3.2057 / 4.2453 | 100.0% / 0 |
| `5K-A-v2` R=1 Stream | [val64_p4_5k_val64s.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/val64_p4_5k_val64s.json) | 4.0549 | 0.5110 | 60.12 | 55.88 | 17W/4T/11L | 3.2341 / 4.3661 | 100.0% / 0 |
| **Stage A 50K R=1 (Atomic)** | [val64_p4_50k_r1_val64s_atomic.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/val64_p4_50k_r1_val64s_atomic.json) | **4.1397** | **0.5273** | **61.19** | **56.70** | 20W/2T/10L | **3.4595** / 4.3839 | 100.0% / 0 |
| **Stage A 50K R=1 (Stream)** | [val64_p4_50k_val64s.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/val64_p4_50k_val64s.json) | **4.1397** | **0.5273** | **61.40** | **56.95** | 20W/2T/10L | **3.4595** / 4.3839 | 100.0% / 0 |
| Stage B 50K R=2 `dHFFN8192` | [val64_p4_50k_r2_val64s_bs1.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/val64_p4_50k_r2_val64s_bs1.json) | 4.1303 | 0.5249 | 59.82 | 55.51 | 21W/4T/7L | 3.3247 / **4.4348** | 100.0% / 0 |

- `BS=1` 分类 `gamma`：Stage B 在 `code` 达 **4.5659**（对比 Stage A `4.2993` 提升 `+0.2666`），但被 `multiturn`（`3.6184 vs 3.7509`）和 `reasoning`（`3.3247 vs 3.4595`）拉平。

**BS=8（全部 64 条，8 波原子批；另附 Streaming 参考）**

| 配置 | 来源 JSON | `gamma` | Accept Rate | Decode (`tok/s`) | E2E (`tok/s`) | W/T/L vs Native | Real / Ext `gamma` | Graph% / Err |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Native Atomic (ref) | [val64_native_val64s_atomic.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/val64_native_val64s_atomic.json) | 4.2428 | 0.5444 | 139.07 | 139.62 | — | 3.3779 / 4.4521 | 100.0% / 0 |
| **Stage A 50K R=1 (`dcg`)** | [val64_p4_50k_r1_val64s_bs8_dcg.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/val64_p4_50k_r1_val64s_bs8_dcg.json) | **4.3613** | **0.5648** | **140.63** | **141.19** | **39W/4T/21L** | **3.4549** / **4.5741** | 100.0% / 0 |
| Stage B 50K R=2 (`dcg`) | [val64_p4_50k_r2_val64s_bs8_dcg.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/val64_p4_50k_r2_val64s_bs8_dcg.json) | 4.3110 | 0.5555 | 138.02 | 138.57 | 34W/2T/28L | 3.3324 / 4.5475 | 100.0% / 0 |
| *(参考)* Native Stream | [val64_native_val64s.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/val64_native_val64s.json) | 4.2218 | 0.5406 | 141.13 | 135.14 | 29W/5T/30L | 3.2199 / 4.4758 | 100.0% / 0 |
| *(参考)* `5K-A-v2` Stream | [val64_p4_5k_val64s.json](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/results/val64_p4_5k_val64s.json) | 4.2485 | 0.5459 | 143.62 | 137.41 | 29W/10T/25L | 3.3854 / 4.4591 | 100.0% / 0 |

### 2.3 `prompts_p1.json` 烟雾集对照（`N=8`, `K=6`）

| BS | Native MXFP4 R=1 (`gamma` / Dec / `T_d1` / `T_tot`) | Stage A 50K R=1 (`gamma` / Dec / `T_d1` / `T_tot`) | Stage B 50K R=2 (`gamma` / Dec / `T_d1` / `T_tot`) |
| ---: | --- | --- | --- |
| 1 | 4.7963 / 68.43 tok/s / 2.530ms / 68.27ms | 4.6440 / 66.37 tok/s / 2.477ms / 67.04ms | 4.7517 / 66.01 tok/s / 2.814ms / 69.14ms |
| 4 | 4.4814 / 103.30 tok/s / 2.915ms / 150.705ms | 4.2756 / 96.49 tok/s / 2.908ms / 151.105ms | 4.5310 / 99.06 tok/s / 3.274ms / 154.080ms |
| 8 | 4.6074 / 160.88 tok/s / 3.154ms / 191.06ms | **4.6972** / 158.21 tok/s / 3.130ms / 185.11ms | 4.5061 / 149.86 tok/s / 3.598ms / 195.88ms |

---

## 3. 循环本身无收益的根本原因（对照 `arXiv:2611.05724` 与 S5000 硬件特性）

1. **QSA 仅支持 `topk=1` 链式验证，无法“并行挂树”**：原论文（Parallel Reconsideration）与 NVIDIA `NeMo AutoModel`（`parallel_reconsideration`）依赖将再思考候选作为旁支挂进 Draft Tree，原有高质量猜想永不被覆盖；QFN 受限于 `qwen_sparse_attn_backend.py` 链式验证，被迫串行覆盖原分布，直接造成 `k=1` 倒扣 `-59`。
2. **512 专家超稀疏 MoE 产生 HBM 带宽放大陷阱**：MTT S5000 硬件本身比 NVIDIA H100/H200 更算力过剩（FP8 `1,000 TFLOPS / 1.6 TB/s = 625 FLOPs/Byte`），但 QFN 的 `E=512, topk=10` 会在低并发下使验证 `M` 扩宽成倍放大激活专家数与 HBM 读权重字节量，外加超过 `QFNMX_FP8_GEMV_MAXM=4` 与 `QSA_TOPK_MAXM=8` 阈值后的核切档，彻底抵消了 S5000 的算力红利。
3. **原生 MTP 自身过重 + 第 2 轮无注意力**：原生 `mtp.layers.0` 已是 512 专家 MoE + QSA 全层（4.86 GiB BF16），Stage A 解冻蒸馏后单轮容量已接近天花板；第 2 轮为控延时被迫省去 QSA 注意力只跑 66M FFN，难以带回上下文修正增益。
4. **248K 大词表限制混合空间**：`V=248,320` 上多跑一次 `lm_head` 耗时 `+0.64~0.81 ms/step`，迫使方案退回 `mix_mode="hidden"` 隐状态混合。

---

## 4. 工程遗产与沉淀资产（后续项目直接复用）

1. **可直接部署的 QFN 蒸馏胜出权重**：`musa:/home/<remote-user>/s5000/looped_mtp/qfn_mtp_p4_50k_r1_mxfp4`
2. **定位并推进修复 `torch_musa` 静默计算缺陷**：`index_add_` 与 `IndexSelectBackward0` 错算 Bug（[musa_index_add_bug_report.md](file:///root/lvllm/ag-repos/musa_index_add_bug_report.md)）
3. **50K On-Policy 高纯度 Prompt 池**：`musa:~/lvllm/mtp_distill_prep/pool/final/`（44,055 train + 5,945 val），可直接复用于下一阶段 **`Qwen/Qwen3.8-27B-FP8`（原生 FP8 Dense 27B）+ Parallel Reconsideration 树形投机** 项目。
4. **SGLang/MUSA 多波 `BS=8` 偶发运行时故障现场记录**：定位为 `draft()` MUSA Graph 回放后触发 `muDNN Concat::Run err 700`（Native 基线亦 2/2 复现，与蒸馏权重及 Looped 补丁无关）。
5. **同期过程报告索引**：
   - [LOOPED_MTP_PHASE1_BASELINE.md](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/dev-docs/LOOPED_MTP_PHASE1_BASELINE.md)
   - [LOOPED_MTP_TRAINING_FREE_ACCEPT_LEN_REPORT.md](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/dev-docs/LOOPED_MTP_TRAINING_FREE_ACCEPT_LEN_REPORT.md)
   - [LOOPED_MTP_PHASE2_DISTILL_REPORT.md](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/dev-docs/LOOPED_MTP_PHASE2_DISTILL_REPORT.md)
   - [LOOPED_MTP_PILOT_AB_REPORT.md](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/dev-docs/LOOPED_MTP_PILOT_AB_REPORT.md)
   - [LOOPED_MTP_50K_DISTILL_REPORT.md](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/dev-docs/LOOPED_MTP_50K_DISTILL_REPORT.md)
   - [LOOPED_MTP_PHASE3_THROUGHPUT_REPORT.md](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/dev-docs/LOOPED_MTP_PHASE3_THROUGHPUT_REPORT.md)
