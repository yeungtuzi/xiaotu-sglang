# RADAR 对比：ds41f MUSA 预填还能借什么（2026-11-25）

> 依据 `xiaotu-llm` 的**参考项目雷达**（`dev-docs/REFERENCE_RADAR.md`，最后核对 2026-11-01；
> 每月 1 号由 `scripts/radar_cron.sh` 刷新，下次 2026-12-01）做一轮「已借 / 还能借 / 不该借」对照。
> 口径：雷达是**为 A100 + CPU 专家线**写的，其性能数字一律不移植；本机数字标来源。
> 触发：J195 phase 采样显示 T=8192 的 MoE 层时间是「编排开销」而非纯 H2D/计算。

## 0. 三份材料的分工（先别重复读）

| 材料 | 日期 | 回答什么 | 对当前 sglang 线的可信度 |
|---|---|---|---|
| `xiaotu-llm/dev-docs/REFERENCE_RADAR.md` | 核对 11-01 / 写入 11-02 | 项目索引 + 每个项目的具体机制 + 否决表 §6 | 二手（读 README/论文/代码，未在本机跑）；**机制可借，数字不可借** |
| `xiaotu-llm/dev-docs/RADAR_COMPARATIVE_2026-10-30.md` | 10-30 | 那一条 CPU 专家线的「已借 / 还能借 7 条」 | 多数条目（槽位配额、置信度截断、CPU 屏障）属于 vLLM CPU 专家，不在本线 |
| 本仓 `dev-docs/JOURNAL.md` J193/J195 | 11-24 | **我们自己的** MoE phase 拆解与 scale 缓存 A/B | 一手实测，本线唯一可用的基线 |

雷达里与**本线（SGLang + MUSA S5000 + ds41f GPU 预填）**直接相关的 P0：FreeToken（full-layer 双缓冲 prefill、prefill 判定法）、Lsglang（pinned-host async H2D ring、`[tier]` 显存定尺、pin 失败可测降级）、xtier（每层槽位配额，只读）；P1：KTransformers（CPU 内核）、moe-routing-observability（测量方法）。

## 1. 已经借完 / 不要重复提案

| 机制 | 出处 | 本线状态 |
|---|---|---|
| 大块 pinned staging + H2D DMA（替代逐专家 18 MB 拷贝） | 本仓 J190 | 已上线（bulk） |
| compact uint8 scale 缓存（消除重复 int32→u8 压缩） | 本仓 J195 | 已上线，**opt-in**；A/B 仅 +3.8%（噪声内） |
| 融合 dequant+GEMM Triton 内核 | 本仓 J191 | 已实现，**线上回退**（45.2 s vs 34.7 s），暂停不作为默认 |
| 分层 phase profiling（host/device 分开） | 本仓 J195 | 已上线（`QFNMX_PHASE_TIMING=1`） |
| INT8×MXFP4 GEMV、热专家驻留、CUDA graph、tile 双缓冲、radix cache | 雷达 §1（xiaotu-llm 线） | 属于 CPU 专家线，**本线不复用**；仅「双缓冲 prefill」概念对应本线 B1 |

## 2. 还能借的（按 ROI 排序）

### B1. 全层双缓冲 prefill 流式 + 跨层预取 —— 雷达 FreeToken / Lsglang

- 出处：FreeToken「full-layer 双缓冲 prefill」（`moe/offload_cache.py`、`pool_policy.py`、arXiv:2608.16157 §3.2/§4.1）；Lsglang「pinned-host async H2D ring」「CUTLASS GPU-prefill 默认（`LK_GPU_PREFILL_ENGINE=cutlass`）」。
- 为什么现在能借：本机 T=8192 命中 **349–378/384（91–98%）**，整层 6.72 GiB、实际命中 5.75–6.23 GiB ⇒ 按命中专家分块只省 8–16% 字节，却制造了路由依赖与 384 次小拷贝。文献（Speculating Experts）也明确：prefill 下任何专家预测都退化为「加载全部」。
- 怎么落地：第 L 层计算时异步预取第 L+1 层（整层按固定 chunk 连续流式），双缓冲交替；T 阈值（建议 ≥4096）启用，小 T 保留现有按命中专家路径。
- 判据：单层 wall ≈ max(copy, compute)，且显存不增长；e2e 8192 与 ruler 同时通过。
- 风险：中（跨层事件正确性、GPU 缓冲翻倍）。

### B2. copy-bound vs compute-bound 判定法 —— 雷达 FreeToken `docs/performance/prefill.md`

- 方法：固定 overlap，逐步加大 prefill 长度；吞吐随 chunk 近似线性 ⇒ copy-bound；几乎不动 ⇒ compute-bound；再看每层 HtoD 是否与 compute stream 并行。
- 为什么适合我们：我们的 phase 数据是「host 编排 302 ms + stage 78 ms + H2D 119 ms + 计算 161 ms」，**既不是纯 copy-bound 也不是纯 compute-bound**，而是 host-bound。这个判定法能验证 B3/B1 是否真的把主项换掉。
- 判据：改造前后各做一次长度扫描；报告「线性度」与 HtoD/compute 重叠率。
- 风险：低（只测不改）。

### B3. GPU 侧路由与分组（grouped GEMM）—— 雷达「跳过零权 GPU job」+ 外部 BR-MoE/MegaBlocks

- 出处：雷达 FreeToken「跳过 CPU 已算的零权 GPU 路由」（#665，GPU 侧 MoE 层 ~3×，内核基准）；BR-MoE 用单 grouped GEMM 消除大量 kernel launch；MegaBlocks block-sparse。
- 本机证据：T=8192 每层路由 host **约 302 ms**（`torch.unique` + 384 次 `(ids==e).nonzero()` 的 Python 循环），占层时间约 45%。
- 怎么落地：一次 `argsort(flat_ids)` + 设备端 `bincount`/前缀和得到专家分段；Python 只按 chunk 循环；token 重排后交 grouped GEMM（可复用现有 Triton 内核的分段，但必须先把 J191 的线上回退原因逐项归因）。
- 判据：route host < 20 ms/层；ruler 不变；8192 e2e 提升可复现（≥3 warm 样本）。
- 风险：低–中（纯性能路径，无精度语义变化）。

### B4. pin 失败显式降级 + 可测代价 —— 雷达 Lsglang 1.6.6

- 出处：`cudaHostRegister` 失败时按 granule/aligned chunk 注册、失败打一行；`LK_PIN_FORCE_FAIL=1` 量出 6.5K prefill **8.48 → 9.62 s（−13.5%）**（其自报，未在本机复现）。
- 与本线关系：我们 staging 只 pin 单块 ring（约 6 GiB），**没有把 269 GiB 专家全 pin**；如果将来尝试更大 pin 窗口，必须先有「强制失败」开关量出自己的代价，而不是静默退化成 pageable。
- 判据：新增 `QFNMX_FORCE_PIN_FAIL=1`，同请求对比；日志必须显式打印 pin 状态。
- 风险：低（可靠性改进）。

### B5. staging 不单独占 VRAM、启动定尺 —— 雷达 Lsglang 1.7.0

- 出处：GPU-pool 的 staging 改为在 pool 已拥有的显存内做；所有 MoE VRAM 区域启动定尺，服务期不分配/不 resize，启动打 `[tier]` geometry。
- 与本线关系：我们每层 GPU 暂存约 6.2 GiB + 计算 buffer，若再加双缓冲会翻倍；应把「pool + KV + staging」放进同一本账，启动时一次规划。
- 判据：启动日志给 geometry；服务期显存不增长；双缓冲后仍不 OOM。
- 风险：低–中（需要显存预算改造）。

### B6. 每层槽位配额（max(GPU, CPU)）—— 雷达 xtier（只读）

- 出处：xtier `planner/`、`cache/pool.py`，按层分配 GPU/CPU 槽位 + TP=2 每 rank 独立 CPU 引擎。
- 与本线关系：**不能跑**（SM86+ 边界；MUSA 更不可能），只读设计。若将来做热专家驻留/decode，可借「按层配额」而不是全局池。
- 判据：仅在 decode 优化阶段评估；当前 prefill 不投入。

### B7. 实验方法论 —— 雷达 moe-routing-observability

- 出处：第三方 4×V100 的 7 个 findings：dtype 审计、PCIe 计数器、重复试验。
- 为什么需要：我们自己的 A/B 出现 227.3 vs 236.0 tok/s（+3.8%），不同进程、各 3 样本，**无法区分真实收益与波动**。
- 怎么落地：同进程内交替 A/B/A/B，≥5 warm 样本，报中位数与极差；同时记录 H2D 字节与实测带宽（而非只看 tok/s）。
- 判据：任何优化必须给出「中位数 + 极差 + 带宽达成率」，否则不算通过。
- 风险：低。

## 3. 明确不该借的

| 方向 | 原因 |
|---|---|
| FreeToken 的 q* 自适应 | 雷达 §9.2 已在本机否决（宿主 212 GB/s，pin 命中 32% 仅 C=1 −1.9%）；本线链路与模型也不同 |
| 预测式专家预取用于 prefill | Speculating Experts 自己写明：prefill 下所有专家活跃，预取退化为 load-all；只适合 decode |
| 减少激活专家数 K′ | 需模型改造/校准，直接威胁 ruler 正确性；本线不改模型 |
| 直接跑 xtier / bloomery | 均要求 SM86+；MUSA 无法运行，只能读机制 |
| 把 72GB 卡自报的 4,894/4,593 tok/s 当目标 | 不同 GPU、不同栈、不同口径；只能作行为对照 |
| 移植 CUTLASS/DeepGEMM/FlashMLA | MUSA 无对应栈；读设计，不移植 |
| 照搬雷达里 A100 的 CPU 专家数字 | 本线专家在宿主 DRAM、计算在 GPU，瓶颈结构不同 |

## 4. 结论：下一步三条（按顺序）

1. **B3 GPU 侧路由/分组**（最低风险，直接消除约 302 ms/层）→ 8192 + ruler，按 B7 口径测量。
2. **B1 全层双缓冲流式 + 跨层预取**（T≥4096）→ 用 B2 判定法验收，确认层时间 ≈ max(copy, compute)。
3. **B5 显存定尺 + B4 pin 显式降级**作为配套，避免双缓冲后 OOM 或静默退化。

**诚实预期**：B3+B1 把 T=8192 从 236 tok/s 推到约 400–500 tok/s 量级；要到 1000 tok/s，还需拆解非 MoE 的约 278 ms/层（attention vs Engram）并上 fp8 计算（本机厂商 fp8 GEMM 703 TFLOPS）。本轮不承诺 1000。

## 5. 与其它文档的关系

- 本文件**取代**同日早些时候基于通用 RADAR 协议写的那版草稿（同路径已重写）。
- `xiaotu-llm/dev-docs/REFERENCE_RADAR.md` 是只读参考，不在本仓修改；它的下次刷新是 2026-12-01。
- 本仓实现与实测记录仍以 `dev-docs/JOURNAL.md` 为准（J195/J196/J197）。
