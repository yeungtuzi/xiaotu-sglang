# RADAR 调研：ds41f GPU prefill 还能借什么（2026-11-25）

> 依据 RADAR 协议（Read → Analyze → Decide → Act → Report）完成一轮文献 + 本机实测调研。
> 本轮不改变生产默认路径；产出是决策与下一阶段实施方案。

## 1. Phase R：Read（读上下文）

### 1.1 本机已测事实（来源：实测，J193/J195）

T=8192、bulk 路径、单层（40 层之一）的 phase 采样中位数：

| 阶段 | 每层耗时 | 说明 |
|---|---:|---|
| 路由 host（`torch.unique` + 每专家 `(ids==e).nonzero()`） | **约 302 ms** | Python/主机侧，串行 |
| 权重 host→pinned staging | 约 78 ms | 主机 memcpy |
| 权重 pinned→GPU DMA | 约 119 ms | 设备事件，约 48–52 GB/s |
| scale（compact 缓存后） | 1.5 ms host / 7.4 ms dev | J195 |
| 专家 dequant+GEMM（设备） | 约 161 ms | 逐专家物化，bf16 GEMM |
| 单层 wall | 约 669 ms | phase-on，含每层一次同步 |

其他关键事实：

- T=8192 时真实命中专家 **349–378 / 384（91–98%）**，命中权重 5.75–6.23 GiB/层；整层全量是 6.72 GiB/层。
- T=2048 时命中 258–366 / 384；因此"稠密流式"只适合大 T。
- MoE 占 T=8192 端到端约 68%（J193）；当前 warm 236 tok/s 量级。
- 本机 fp8 能力：厂商 GEMM 4096³ 实测 703 TFLOPS，bf16 374–397 TFLOPS；Triton fp8 仅 74 TFLOPS（J 系列早期标定）。
- 融合 Triton kernel 在驻卡合成权重上 T=8192 为 221.6 ms/层，但线上集成为 45.20 s/181 tok/s，慢于 bulk（34.68 s/236 tok/s）——**线上集成问题未解释清楚前不能重启该路线**。

### 1.2 外部工作（来源：论文/公开实现）

1. **Speculating Experts**（[ar5iv 2603.19289](https://ar5iv.labs.arxiv.org/html/2603.19289)）
   - 用 quasi-hidden state 预测下一层专家，H2D 与当前层计算重叠；YALIS 实现中 TPOT 降 5–14%。
   - **明确结论：prefill 阶段所有专家基本都活跃，任何专家预测/预取都退化为"加载全部专家"**；该文因此只分析 decode。
   - 实现要点：pinned CPU 专家权重、双缓冲、跨层异步拷贝、等待-预取与计算重叠。
   - 理论上界：`ΔT = Σ min(t_copy, t_compute)`，最大 2×。
2. **PreScope**（[ar5iv 2509.23638](https://ar5iv.labs.arxiv.org/html/2509.23638)）
   - 预测驱动的跨层专家调度；pinned host memory + 异步传输，达到 **79% PCIe 带宽利用率**。
3. **MoE-Balance**（[ACM 3770743.3803978](https://unpaywall.org/10.1145/3770743.3803978)）
   - 跨层预取 + **分块（chunked）异步传输**，让权重加载与计算重叠，减少 GPU 空闲。
4. **HybriMoE**（[IEEE 11133274](https://ieeexplore.ieee.org/document/11133274)）
   - intra-layer CPU/GPU 动态负载均衡 + impact-driven inter-layer prefetch。
5. **MegaBlocks**（[MLSys 2023](https://proceedings.mlsys.org/paper_files/paper/2023/file/5a54f79333768effe7e8927bcccffe40-Paper-mlsys2023.pdf)）
   - 按专家分块、block-sparse 计算，避免逐专家小算子的调度开销。
6. **BR-MoE**（[ACM 3832810.3832877](https://dl.acm.org/doi/10.1145/3832810.3832877)）
   - 把 top-k 后的 token 重排成紧凑布局，**单个 grouped GEMM 内核执行所有专家**，消除大量 kernel launch。
7. **Structured Expert Routing**（[ACM 3770743.3807684](https://dl.acm.org/doi/pdf/10.1145/3770743.3807684)）
   - 主动减少激活专家数 K′，报告生成吞吐 +60%；但需要模型侧改造/精度权衡。

## 2. Phase A：Analyze（备选方案）

### 备选 1：大 T 稠密流式 + 跨层双缓冲预取（Dense-Stream）

prefill 不再按"命中专家"分块，而是把整层 6.72 GiB 按固定 chunk 连续流式搬上卡；第 L 层计算时异步预取第 L+1 层，双缓冲交替。

- Pros：路由依赖消失；H2D 变成单条连续流，易跑满带宽；与计算重叠后层时间 ≈ max(copy, compute)；与本机 91–98% 命中率吻合（多传仅 2–16% 字节）。
- Contras：小 T 浪费带宽（T=2048 命中 67–95%）；需要 pinned/注册内存或大 pinned ring；需要跨层事件/双缓冲，正确性风险；需要按 T 切换策略。
- Impact：`tools/qfnmx_cpu_moe.py` bulk 路径、`launch_ds41f.sh` 新开关。
- Risk：**中**（内存与同步）。

### 备选 2：GPU 侧路由与分组（GPU-Route）

把 `unique`、`(ids==e).nonzero()` 的 384 次主机循环替换为一次 GPU `argsort`/`bincount` + 设备端偏移表；Python 只做固定次数（如 chunk 数）的循环。

- Pros：直击实测 **302 ms/层**（约占 T=8192 层时间 45%）；无精度风险；与备选 1 可叠加。
- Contras：排序/前缀和本身有成本，需要实测；此前 fused kernel 已做 segmentation 但线上仍回退，说明还有别的集成开销，必须逐项归因。
- Impact：同上，另需改造分段与 token 重排。
- Risk：**低–中**。

### 备选 3：预测式专家预取（Predictive-Prefetch）

照搬 Speculating Experts / PreScope，用隐状态预测下一层专家，异步预取。

- Pros：decode 阶段有 5–14% TPOT 实测收益；参数-free 版本可直接用；有开源实现。
- Contras：**论文明确指出 prefill 退化为 load-all**；我们的目标是 prefill；预测误差还可能影响精度。
- Impact：decode 路径，非当前瓶颈。
- Risk：**低收益 / 中复杂度**（对 prefill 而言）。

### 备选 4：减少激活专家数 / 结构化路由（K′-Reduction）

- Pros：线性减少 H2D 与计算，文献报告 +60% throughput。
- Contras：需要模型改造/校准，直接威胁 ruler 正确性与模型质量；不符合"不改模型"的当前约束。
- Risk：**高**。

### 备选 5：TileLang / 厂商 fp8 计算（FP8-Compute）

- Pros：本机 fp8 GEMM 703 TFLOPS，显著高于 bf16 374–397；expert_dev 161 ms 有下压空间。
- Contras：Triton fp8 实测只有 74 TFLOPS；需要布局/scale 适配；在路由与 H2D 未解决前，收益被掩盖。
- Risk：**中**（工程量大，放在第二阶段）。

## 3. Phase D：Decide（决策）

**决策：采用「备选 1 + 备选 2」的组合，作为下一阶段主线；备选 3 仅用于 decode；备选 4 不采纳；备选 5 列为第二阶段。**

理由（基于本机实测，而非直觉）：

1. 当前层时间 669 ms 中，路由 host 302 ms + staging 78 ms 是纯编排开销，H2D 119 ms、计算 161 ms 才是"物理工作"。即便 H2D 不变，去掉编排并让 copy/compute 重叠，层时间有望降到约 200–250 ms（MoE 部分），这是 2–3× 的空间。
2. 大 T 命中率 91–98%，"稠密流式"只多传 2–16% 字节，却换来无路由依赖的连续 DMA——与 Speculating Experts 对 prefill 的结论一致。
3. GPU-Route 风险最低、收益最直接，且是稠密流式的前置（分段表必须先在 GPU 上算好）。
4. 预测式预取在 prefill 被论文自己否定；K′ 削减会破坏正确性；fp8 要等编排开销消失后才成为主项。

**失效条件（何时重新考虑）**：

- 实测整层连续 H2D 带宽低于 40 GB/s，或 pinned/注册大内存不可行；
- T=8192 真实命中率降到 80% 以下（稠密流式浪费变大）；
- 改造后 ruler 任一指标失败，或端到端 8192 无改善；
- 非 MoE 部分（attention/Engram）实测占比超过 MoE，成为新主项。

**可逆性：中等**——保留现有 bulk 路径与开关，新增 dense-stream 作为可选模式，失败可回退。

**预期边界（诚实估计）**：该组合主要压缩 MoE 编排与重叠拷贝，预计 T=8192 从 236 tok/s 提升到约 400–500 tok/s 量级；要达到 1000 tok/s 还需同时优化非 MoE 部分（约 278 ms/层，需进一步拆 attention vs Engram）以及 fp8 计算。本轮不承诺 1000。

## 4. Phase A：Act（本轮执行）

- [x] 记录 A/B 交叉测量：baseline A1 warm 中位 227.3 tok/s（3 样本：229.4/221.3/227.3），compact-scale-cache B warm 中位 236.0 tok/s（3 样本：228.2/236.0/239.0），差异约 +3.8%，落在系统波动内；两组 ruler 均 PASS → **缓存继续 opt-in，不默认启用**。
- [x] 形成本调研文档与 JOURNAL J196。
- [ ] 下一步实现顺序（下轮开始）：
  1. GPU-Route：单次 `argsort(flat_ids)` + `bincount` 得到专家分段；用固定 chunk 循环替代 384 次 Python 迭代；先只改 bulk，保持数值路径不变，跑 ruler + 8192。
  2. Dense-Stream：按 T 阈值（如 ≥4096）启用整层连续流式；双缓冲 + 跨层预取；测量实际带宽与层时间。
  3. 重新评估 fused/TileLang：只有当编排开销消失、计算成为主项时。
- [ ] 每步写 JOURNAL 并同步 `master` / `exp/causal-dump`。

## 5. Phase R：Report（报告）

### 决策
采用 Dense-Stream + GPU-Route 组合；预测式预取留给 decode；K′ 削减不采纳；fp8 第二阶段。

### 变更
- 新增 `dev-docs/RESEARCH_MOE_PREFILL_2026-11-25.md`（本文件）。
- `dev-docs/JOURNAL.md` 增加 J196（A/B 结果 + 调研结论）。

### 验证
- 本机 phase 数据、unique-expert 探测、scale 缓存 A/B 均为实测；外部结论均附链接。
- 本轮未改服务代码，无回归风险。

### 技术债
- A/B 仅各 3 个 warm 样本（不同进程），需在同一进程内交替更稳；B 组 ruler 已补跑 PASS。
- fused 线上回退原因仍未逐项解释（staging/分块/同步），在 Dense-Stream 前必须先归因，否则可能重蹈覆辙。

### 下一步
实现 GPU-Route（低风险、直接消除 302 ms/层），再叠加 Dense-Stream；同步拆解非 MoE 的 278 ms/层。
