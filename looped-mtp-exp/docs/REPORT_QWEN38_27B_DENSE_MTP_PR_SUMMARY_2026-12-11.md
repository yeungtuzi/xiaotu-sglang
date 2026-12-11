# 总结报告：Qwen3.8-27B-FP8 稠密 MTP 蒸馏 + 树形验证 + Parallel Reconsideration（S5000 单卡）

- 日期：2026-12-11
- 硬件：MTT S5000 80GB ×1（`MUSA_VISIBLE_DEVICES=0`，TP=1，`MAX_RUNNING_REQUESTS=8`，`CUDA_GRAPH_MAX_BS_DECODE=8`）
- 软件：容器 `qfn-looped-mtp-50k`，`/h/sgl-musa-0516`（11 项 PR v2/Logit 去重/FutureMap 补丁，`--check` 11/11 `marker=True`），MUSA 5.2 栈
- 数据来源：`tools/qwen38_27b_pr/results/*.json`（文中每条数字后注明文件）；计划书 `dev-docs/PLAN_QWEN38_27B_PARALLEL_RECONSIDERATION.md`；归档 `dev-docs/ARCHIVE_QFN_LOOPED_MTP_2026-12-10.md`
- 验收汇总：`tools/qwen38_27b_pr/results/phase4_acceptance_summary.json`（`status: completed`，双端 md5 一致）

---

## 1. 结论摘要

1. **基线**：无投机 decode 在 `prompts_val64_short` 上 BS=1/4/8/16 为 26.42 / 81.60 / 148.27 / 261.68 tok/s（`p1b_mat_tp1_nospec.json`）。
2. **树形 MTP 的收益**是实测正收益，且主要来自接受长度：链式 K=3（`gamma=3.01`）→ 树形 K=3/tk=2/M=8（`gamma=3.39`，+12.6%）→ 树形 K=5/tk=2/M=16（`gamma=4.32`，+43.5%）；BS=1 吞吐 26.42 → 54.14（**2.05×**，`p1b_mat_tp1_tree_k5_tk2_m16.json`）；50K 蒸馏后 K=6 在 BS=8 达 **216.83 tok/s（无投机基线 148.27 的 1.46×）**（`p4_mat_ctrl_64k_k6_m16.json`）。
3. **循环（R=2）MTP 无净收益**：QFN 归档中 R=2 相比 R=1 在 BS=1 为 59.82 vs 61.40 tok/s、BS=8 为 138.02 vs 140.63 tok/s，`gamma` 同步下降（4.3110 vs 4.3613）（`ARCHIVE_QFN_LOOPED_MTP` §2 表）。循环的代价是固定草稿延迟，收益被首步倒扣吃掉。
4. **MoE（QFN）不适用 PR 方案**：`E=512, topk=10` 使 verify 扩宽成倍放大专家搬运字节量；QSA 仅 `topk=1` 链式验证，PR 只能串行覆盖原分布（`k=1` 净倒扣 `-59` token）；MTP 头为 512 专家 + QSA 全层 4.86 GiB BF16，第 2 轮被迫砍掉注意力（归档 §3）。
5. **稠密 27B 的收益**来自部署形态与验证形态：权重 28.77 GiB → 单卡 TP=1，消除 TP All-Reduce；verify 扩树不再放大权重搬运（一次读权重对应更宽验证树），M=16→M=24 verify 仅 +12.9%（53.77→60.72 ms，`phase3_gate3_summary.json` `phase1b_roofline_tp1_tuned`）。
6. **PR v2 未达收益目标**：离线模拟 `gamma` 相对 Control 为 +0.9%（K5/M16：4.9492 vs 4.9058）且低于「放开 topk=3/4 叶子槽」的对照组（4.9733）；真机 216.83→206.64（短文本 BS=8，−4.7%）、64.92→61.72（长文本 BS=4，−4.9%）。原因是多一轮 PR 前向（约 15.59 ms/step 量级）抵消了接受长度增益。

---

## 2. 基线数据（同留出集、同口径）

口径：`prompts_val64_short.json`，`max_new_tokens=256`，`SPEC_TOPK=2`，`SPEC_DRAFT_TOKENS=16`，`musa_graph_true_pct=100.0`，`ruler PASS`，`error_lines=0`。

| 配置 | BS=1 | BS=4 | BS=8 | BS=16 | gamma(1/4/8) | 来源 |
|---|---:|---:|---:|---:|---|---|
| No-Spec | 26.42 | 81.60 | 148.27 | 261.68 | — | `p1b_mat_tp1_nospec.json` |
| 链式 M=4（K=3，tk=1，hot_32k） | 54.58 | 163.66 | **257.23** | **366.91** | 2.91/2.90/2.90 | `p2a_mat_tp1_chain_m4_32k.json` |
| 树形 K=3 tk=2 M=8 | 52.87 | 133.97 | 218.77 | — | 3.44/3.41/3.37 | `p1b_mat_tp1_tree_k3_tk2_m8.json` |
| 树形 K=5 tk=2 M=16（hot_32k） | 54.14 | 142.17 | 187.11 | — | 4.23/4.26/4.29 | `p1b_mat_tp1_tree_k5_tk2_m16.json` |
| 树形 K=5 tk=2 M=16（hot_64k） | 59.58 | 152.39 | 204.53 | — | 4.18/4.20/4.27 | `p2a_mat_tp1_tree_m16_64k.json` |
| Control 50K 蒸馏 K=5（onpolicy_64k） | 60.43 | 156.11 | 207.37 | — | 4.27/4.31/4.31 | `p4_mat_ctrl_64k_k5_m16.json` |
| **Control 50K 蒸馏 K=6（onpolicy_64k）** | **64.00** | **160.91** | **216.83** | — | 4.68/4.53/4.63 | `p4_mat_ctrl_64k_k6_m16.json` |
| PR v2 50K K=5 Leaf | 59.75 | 156.10 | 206.64 | — | 4.39/4.40/4.38 | `p4_mat_prv2_64k_k5_m16.json` |

长文本（`prompts_val32_long_1k_4k.json`，32 条 1K–4K prompt，256 new tokens，BS=1/4）：

| 配置 | BS=1 | BS=4 | gamma(1/4) | p50 e2e(1/4) s | 来源 |
|---|---:|---:|---|---|---|
| Native 草稿 K=5 | 40.69 | 62.39 | 4.08/4.18 | 4.135/2.250 | `p4_long_native_64k_k5_m16.json` |
| Control 50K K=5 | 40.86 | **64.92** | 4.13/4.28 | 4.074/2.251 | `p4_long_ctrl_64k_k5_m16.json` |
| Control 50K K=6 | 40.88 | 60.59 | **4.31/4.39** | **3.682/1.868** | `p4_long_ctrl_64k_k6_m16.json` |
| PR v2 K=5 Leaf | 40.30 | 61.72 | 4.21/4.20 | 4.214/2.252 | `p4_long_prv2_64k_k5_m16.json` |

观察（实测，非推断）：
- 高并发（BS≥8）下**小 M 更大吞吐**：链式 M=4 在 BS=8 为 257.23，高于树形 M=16 的 187.11/204.53；BS=16 链式 M=4 达 366.91。代价是 `gamma` 从 4.3 降到 2.9。
- 长文本场景 K=6 的 `gamma` 最高（4.31/4.39）但 BS=4 吞吐 60.59 低于 K=5 的 64.92：更多草稿步的前向开销超过接受长度收益。
- 长文本吞吐整体低于短文本（BS=4：64.92 vs 156.11），差异来自 1K–4K prompt 的 prefill 与 chunked prefill（`--chunked-prefill-size 32768`）占比。

---

## 3. 为什么 MoE（QFN `Qwen3.8-Flash-Next`）不适用该方案

依据 `ARCHIVE_QFN_LOOPED_MTP` §3 与 `PLAN_...` §1 对照表，四个约束互为因果：

1. **QSA 仅 `topk=1` 链式验证**：PR 论文与 `NeMo AutoModel parallel_reconsideration` 的收益前提是把再思考候选作为**旁支**挂进 Draft Tree、原 `R=1` 路径不被覆盖。QFN 的 `qwen_sparse_attn_backend.py` 只支持链式 verify，再思考只能**串行覆盖**原分布，实测首步净倒扣 `-59` token（`val_1k` 总净增益仅 `+31`）。
2. **`E=512, topk=10` 的 HBM 放大**：S5000 是 `1,000 TFLOPS FP8 / 1.6 TB/s = 625 FLOPs/Byte` 的算力过剩型平台，本应靠扩宽 verify `M` 掩盖权重搬运；但 MoE 在低并发下 verify 扩宽会**成倍放大激活专家数与读权重字节量**，且超过 `QFNMX_FP8_GEMV_MAXM=4`、`QSA_TOPK_MAXM=8` 阈值后核切档，扩树红利被吃光。
3. **原生 MTP 头过重**：1 层 QSA + 512 专家 MoE（4.86 GiB BF16）；50K 单轮蒸馏后容量接近上限，第 2 轮为控延时只能跑 66M FFN（无注意力），拿不回上下文修正增益。
4. **`V=248,320` 双跑 `lm_head`**：多一轮草稿 `lm_head` 实测 `+0.64~0.81 ms/step`，迫使方案退回 `mix_mode="hidden"`，进一步削弱再思考的表达能力。

对照结果：同样是「循环 R=2」，QFN 上 BS=1 为 59.82 vs R=1 的 61.40 tok/s（−2.6%），BS=8 为 138.02 vs 140.63（−1.9%），BS=8 的 `gamma` 4.3110 vs 4.3613（−1.2%）；即**循环在 MoE+链式验证下为负收益**。

---

## 4. 稠密模型的收益

| 维度 | QFN（MoE） | Qwen3.8-27B-FP8（Dense） | 实测影响 |
|---|---|---|---|
| 权重与部署 | ~37 GB ×2，必须 TP=2 | 28.77 GiB，TP=1 | 单卡 80 GB 净留 ~50 GB 给 KV/GDN 状态；消除 TP All-Reduce；一台 8 卡可开 8 路独立服务 |
| verify 扩宽 | 专家数随 M 放大 | 权重只读一次，M 只增激活 | M=16→M=24 verify 53.77→60.72 ms（**+12.9%** 换 `gamma` 4.3207→4.4912，**+3.9%**）（`phase3_gate3_summary.json`） |
| MTP 头 | 4.86 GiB BF16（512 专家+QSA） | ~0.42 GB FP8 / ~0.85 GB BF16 | 可整层并行重跑（含 Attention + `ReconsiderationKV`），不必砍成纯 FFN |
| 注意力 | 定制 QSA（`topk=1`） | 48 层 GDN + 16 层 GQA 混合 | `hybrid_linear_attn_backend.py:619` 已支持 `topk>1` 树形验证（`retrieve_next_token/sibling/parent` + `scatter_mamba_states_after_mtp_verify`），实测树形 + MUSA Graph 100.0% 稳定 |

分段耗时（`phase1b_roofline_tp1_tuned`，单卡 roofline 调优后）：

| 树预算 | draft | verify | draft_extend | total | gamma | tok/s |
|---|---:|---:|---:|---:|---:|---:|
| M=16, K=5, tk=2 | 15.59 ms | 53.77 ms | 6.60 ms | 75.97 ms | 4.3207 | 50.92 |
| M=24, K=5, tk=3 | — | 60.72 ms | — | 87.05 ms | 4.4912 | 46.47 |

结论：在 S5000 上 Dense FP8 的 verify 已接近「扩树几乎免费」的平台区（M+50% → 时间 +12.9%），但当前 64K 树 M=16 已处在「吞吐拐点」——继续扩 M 会因 `gamma` 增幅（+3.9%）小于时间增幅（+14.6%）而降低 tok/s。

---

## 5. 树形 vs 循环 MTP 的具体收益

| 形态 | 配置 | gamma | 8×128 tok/s | 相对链式 K=3 |
|---|---|---:|---:|---|
| 链式 | K=3（M=4） | 3.0029 | 47.07（`p1a_ab_tp1_chain_k3.json`） | — |
| 链式 | K=5（M=6） | 3.4949 | 48.48（`p1b_rf_tp1_chain_k5_m6.json`） | +16.4% gamma / +3.0% tok/s |
| 树形 | K=3, tk=2, M=8 | 3.3907 | 48.33（`p1b_rf_tp1_tree_k3_tk2_m8.json`） | +12.9% gamma / +2.7% tok/s |
| 树形 | K=5, tk=2, M=16 | 4.3207 | **50.92**（`p1a_ab_tp1_tree_k5_tk2_m16.json`） | **+43.9% gamma / +8.2% tok/s** |
| 树形 | K=6, tk=3, M=32 | **4.7850** | 47.37（`p1b_rf_tp1_tree_k6_tk3_m32.json`） | +59.3% gamma / +0.6% tok/s |

要点：
1. **树形的收益体现在 `gamma`**（+43.9%），吞吐在 8 并发上只兑现 +8.2%，因为 verify `M` 从 4 涨到 16。
2. **`gamma` 与吞吐不是单调关系**：K=6/M=32 的 `gamma` 最高（4.785），但 tok/s 回落到 47.37（与 K=3 持平），说明 64K 词表下更深的草稿链带来的 draft 延迟已经抵掉接受长度。
3. **循环（R=2）单独作为形态不成立**：QFN 上 R=2 相比 R=1 无净收益（−1.9% tok/s、−1.2% gamma），根因是每轮固定草稿延迟 + 首步覆盖式再思考倒扣。稠密模型上 PR v2 是「并行再思考」而非纯循环，离线 `gamma` 提升 +0.9%，但真机被一轮前向抵消（−4.7%/−4.9%），仍未跨过正收益门槛。
4. **50K On-Policy 蒸馏的增量**：native 树形 K=5/M=16 的 8×128 tok/s 为 50.92，50K 蒸馏后 K=5 仍是 207.37（BS=8，矩阵口径不同不宜直接比），同矩阵内 K=5→K=6 为 +4.6%，K=5 蒸馏 vs PR v2 为 −0.35%。蒸馏的收益体现在 `gamma` 上界（K=6 达 4.68）与长文本稳定性（长文本 4 组全 PASS）。

---

## 6. PR v2 现状（离线 vs 真机）

离线（`val_1k` 199,219 个位置，`p3_pr_v2_nondup_eval.json`、`phase3_gate3_summary.json`）：

| 树预算 | Control | Control 放开 rk3/4 叶子 | PR v2（non-dup, sc=1.0, Leaf） | PR v2（expand, honest） |
|---|---:|---:|---:|---:|
| K5/M16 | 4.9058 | **4.9733** | 4.9492 | 4.9784 |
| K6/M16 | 5.3915 | **5.4541** | 5.4277 | 5.4485 |
| K5/M24 | 4.9323 | **5.0651** | 5.0386 | 5.1365 |

深度诊断（k=0）：`r1_t2=0.9529`；在 miss2 条件下 `P(rk3/4)=0.5121`、`P(PR raw t2)=0.182`、去重后 `P(PR non-dup t2)=0.4168`、其中相对 rk3/4 的新增仅 `0.0559`；PR raw 与 r1/t2 重复率 `0.403`，去重后 `0.0`。

判读：
1. **PR 的独立增益小于「直接放开 topk=3/4 叶子槽」**（4.9492 vs 4.9733），说明 PR 候选与现有树槽高度重叠（novel 仅 5.6%）。
2. Logit 去重把重复率从 0.403 压到 0.0，但没有转化为 `gamma` 增量——去重省下的是无效槽位，未带来新信息。
3. 真机三组（短文本 K=5、长文本 K=5、长文本 K=6 对照）均未超越 Control，与离线结论一致。**当前不建议上线 PR v2**。

---

## 7. 后续展望（按收益/成本排序）

1. **分档树预算（预期 +20% 以上聚合吞吐）**：已有数据点显示 BS≥8 时链式 M=4（257.23）/BS=16（366.91）显著高于树形 M=16（187–205）。建议按并发做两档：`BS≤4` 用 M=16 保 `gamma`，`BS≥8` 用 M=4–8 保聚合吞吐；需补测 M=8 在 BS=8/16 的完整矩阵（含长文本）。
2. **Draft 词表裁剪（预期 −12% draft 时间）**：`lm_head` 248K 在 M=1 实测 1.971 ms（linear 1.925 + argmax 0.046），占 15.59 ms draft 的 12.6%（`p1a_lm_head_microbench.json`）；`onpolicy_64k` 的 val response 覆盖 99.28%、`onpolicy_32k` 97.15%（`p3_onpolicy_token_map_audit.json`）。64K 裁剪对精度影响可接受，是明确可做的下一步。
3. **32K 组合异常定位（阻塞项，先禁用）**：挂死只出现在「导出蒸馏草稿 + `onpolicy_32k`」，同长度 native + `hot_32k` 通过（`p2a_mat_tp1_tree_m16_32k.json` 16/16、32/32、32/32）。需查导出 checkpoint 的 draft vocab id 空间与 token map 的匹配关系、以及 `onpolicy_32k` 在 verify 展宽下的路径；诊断盲区为 py-spy 权限不足、未启用 coredump。
4. **PR v2 若要救**：必须把再思考前向并入同一次 verify batch（省掉约 15.59 ms 的独立前向），并验证 Halt Gate 在高并发下的行为；离线先证明「并入后 `gamma` > Control 放开 rk3/4」（即 >4.9733 @K5/M16）。做不到就归档，不建议继续投入真机机时。
5. **长文本 BS=8 缺口**：本轮长文本只测到 BS=4（受 M=16 显存与 `MAX_RUNNING_REQUESTS=8` 约束）。补测时需评估 KV/GDN 状态占用（1K–4K prompt + 256 输出）是否允许 `CUDA_GRAPH_MAX_BS_DECODE=8` 与 M=16 同时成立。
6. **TP=2 对照未做**：本轮全部 TP=1。TP=2 在 `3.2 TB/s` 聚合带宽下的 verify 平台可能不同，值得作为独立对照，但优先级低于第 1、2 项。
7. **多波 `BS=8` 稳定性**：QFN 归档记录过 `muDNN Concat::Run err 700`（Native 基线同样复现）；本轮 16 组长文本+短文本矩阵 `http_errors=0`、`error_lines=0`，未复现，但仅覆盖单波。

---

## 8. 覆盖范围与已知局限

已覆盖：
- 短文本 `prompts_val64_short`：BS=1/4/8（部分配置含 16），7 种投机配置 + No-Spec 基线；
- 长文本 `prompts_val32_long_1k_4k`（32 条）：BS=1/4，4 种配置；
- 16 组门禁（smoke 6 + 短文本 6 + 长文本 4）全部按 `ruler PASS(C1=C2=C3=0.0)`、`musa_graph_true_pct=100.0%`、`http_errors=0`、`error_lines=0`、前后 `FREE_GPUS=8` 判定。

未覆盖/局限：
- 长文本未测 BS=8/16；TP=2 未测；多波并发未测；
- `p4_mat_ctrl_32k_bf16_k5_m16` 未执行（汇总记 MISSING）；
- 长文本 1K–4K 的 prompt 长度分布未做分层统计（仅按 32 条整体均值）；
- PR v2 的 `expand` 模式只做离线模拟，未上真机（真机只测 Leaf）。

---

## 9. 上线推荐

| 场景 | 配置 | 依据 |
|---|---|---|
| 默认（长文本为主，BS≤4） | Control 50K KD + `bf16` 草稿（`unquant`）+ K=5/tk=2/M=16 + `onpolicy_64k` | 长文本 BS=4 最高 64.92 tok/s，`gamma` 4.28 |
| 短文本为主（BS=8） | 同上，K=6 | 216.83 tok/s，比 K=5 高 4.6% |
| 高并发（BS≥8） | 建议改用 M=4–8（待补测确认） | 链式 M=4 在 BS=8/16 为 257.23/366.91，高于树形 M=16 |
| 禁用 | `onpolicy_32k` + 导出蒸馏草稿；PR v2 真机部署 | 前者可复现看门狗挂死；后者真机净负 |

必带参数：`MAX_RUNNING_REQUESTS=8 CUDA_GRAPH_MAX_BS_DECODE=8`（否则 Hybrid GDN 48 层 `intermediate_ssm_state_cache` 按 48 路分配会 OOM）；草稿必须 `--speculative-draft-model-quantization unquant`。
