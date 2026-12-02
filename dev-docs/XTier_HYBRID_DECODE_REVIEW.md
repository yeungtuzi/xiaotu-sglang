# XTier 混合 decode 实现调研（供本项目选型参考）

> 调研对象：[`a775828b-dot/xtier`](https://github.com/a775828b-dot/xtier)（Apache-2.0，82★，2026-11 仍在更新）
> 调研时间：2026-12-01 ｜ 结论面向本项目 ds41f（DeepSeek-V4.1-Flash，单卡 MTT S5000，TP=1）
> 所有引用的外部数字均来自 XTier 官方 README / docs / 报告，非本机实测，已在文中标注「XTier 实测」。

## 1. XTier 是什么

SGLang 官方 main 的**插件**（不改 SGLang 源码，只用插件框架钩子，挂在上游 KTransformers 混合推理的入口上），
做 CPU/GPU 分层 MoE：专家同时分布在显存与内存两层，**按热度放置、按需调度**；NVMe 只放大嵌入表的行
（DeepSeek 的 Engram、Qwen 的 PLE）。模型无关（包在官方 `FusedMoE` 的量化方法外面）。

结构（[README](https://github.com/a775828b-dot/xtier)）：

| 目录 | 职责 | 对我们最关键的点 |
|---|---|---|
| `backend/` | 混合 MoE 后端：权重加载完即交给 CPU 引擎 | **解码走信箱（CUDA 图可捕获）**，prefill 走 GPU 分组 GEMM 或 CPU |
| `cache/` | 热专家缓存 | **每层槽数可不同**；全部常驻的层不经 CPU；自适应换入换出；常驻层 prefill 直接在槽上算；**第二张卡当热专家池**（`XTIER_GPU2_SLOTS`）；冷专家池（`XTIER_COLD=1`） |
| `planner/` | 规划器 | 本机探测 GPU/CPU 耗时 + 路由档案 → 显存预算内**按 CPU 与 GPU 同时算完**分配每层槽数 |
| `engine/` | CPU 引擎绑定 | **绑核、锁页内存**（`XTIER_THREADS` 默认 112、`XTIER_MAIN_CPUS=auto`） |
| `csrc/` | CPU 引擎 | AVX-512/AVX2 专家内核、NUMA 线程池、**CPU↔GPU 信箱通信** |
| `packs/` | 加速包 | hy4_flash / qwen4_exp / glm5_next / **deepseek_v4** / minimax_m3 / speculative |
| `tools/` | 工具 | `plan_probe` / `plan_trace` / `plan_auto` / `plan_calibrate`、`mem_guard`、`low_cpu` |

## 2. 它跑出来的 decode 一步构成（XTier 实测，最有参考价值）

条件（[decode-step 报告](https://github.com/a775828b-dot/xtier/blob/main/docs/reports/2026-11-11-decode-step.md)）：
DS V4.1 Flash 1017、单卡 RTX PRO 5000 72 GB + 2× EPYC 9334（NPS4）+ 384 GiB DDR5、
每层 35 槽 + 弹性槽、DSpark、单请求 16K 上下文、**一步 29.4 ms（≈34 tok/s）**：

| 部分 | 每步 | 关键数字 |
|---|---:|---|
| 40 层 GPU 算**热专家** | 11.2 ms | 每层约 260 MB MXFP4（约 14 个专家），**约 1.0 TB/s** |
| 40 层 GPU 算注意力一侧 | 8.3 ms | 每层约 160 MB FP8 投影（wq_a/wq_b/wo_a/wo_b/共享专家） |
| 40 层 **GPU 等 CPU 算其余专家** | **5.3 ms** | 3.2–5.3 ms，**热专家命中率 0.59–0.69** |
| 词表头 + 收尾 | 1.4 ms | BF16 词表头 1.32 GB/步 |
| 草稿模型（3 层）一遍 | 3.0 ms | FP8 投影 1.41 ms、词表头 0.61、热专家 0.54 |
| 两遍之间 | 0.2 ms | 采样/调度 |

每层粒度：**CPU 侧 330–350 µs（8–9 个专家）**，GPU 侧约 280 µs；每层「等 CPU」中位数 **77 µs**，
41% 的调用等不到 40 µs（CPU 先算完），5% 超过 435 µs。热专家换入拷贝在另一条流上，每步约 1,520 次、14.8 ms，**与计算重叠**。

**这张表说明的核心结论**：他们并不是「把 MoE 全放 GPU」，而是
**GPU 自己算 15–35 个热专家 + CPU 算剩下的，两边并行**，于是「等 CPU」只占一步的 18%。
GPU 侧读权重 1.0–1.15 TB/s 已到带宽，所以他们把优化重点放在**小批量 GEMM 内核**（FP8 投影 5/10/12 行走 FlashInfer b12x：
wq_b 158→37 µs、wo_b 125→40 µs，两个请求同时每步 52.3→44.0 ms）。

## 3. 逐项对照：我们已经有什么、缺什么

| XTier 的关键设计 | 本项目现状 | 差距/机会 |
|---|---|---|
| **信箱（decode 零同步，可进 CUDA 图）** | 每层 `stream.synchronize()` + 3 次 D2H，实测 `sync=0.82 ms/层`（占 bs=1 一步的 47%） | **最大单点差距**：把 topk/权重经锁页信箱交换，去掉 per-layer 全同步 |
| 热专家池（每层可不同槽数） | `tools/hot_expert_pool.py`（FP8 槽 + seed 用表），默认关 | 有了，但**没有按层分配**、没上线 |
| 规划器（探测 + 路由档案 → 每层槽数） | `probe/expert_profile.py` 有命中率曲线与 `allocate_slots`，但用「贪心/平均」而非「CPU/GPU 同时算完」 | 改判据为 `GPU_算完时间 ≈ CPU_算完时间` 的最优分界 |
| 弹性热专家槽（prefill 用不完的显存给 decode） | 无 | 我们有 prefill 只走 20 层、decode 40 层的结构，**天然有这条缝** |
| 第二张卡当热专家池（`XTIER_GPU2_SLOTS`） | **GPU2 完全空闲** | ds41f 是 TP=1，正好可以照抄「第二卡只放热专家、结果经内存加回」 |
| 绑核 + 锁页内存（`XTIER_THREADS=112`） | 引擎有 NUMA 池；实测变体/线程数都停在 ~320 GB/s（平台 600） | 照抄其绑核/锁页做法，并查大页 |
| 未命中专家 GPU 代算（默认关） | 无 | 可作为 bs=1 的「尾巴」优化（5% 调用 >435 µs） |
| 冷专家池（NVMe） | 无 | 我们内存 2.2 TB，384 专家/40 层全放得下（约 300 GiB），**不需要** |
| 小批量 GEMM 分档（1/4/5/6/10/12 行走快内核） | 现有 Triton FP8 路径慢 4.3× | 与「MUSA 上小 M 内核」是同一类问题，可借鉴其**按行数分档**的做法 |

## 4. 可直接参照的四个方案（按预期收益/成本排序）

### 方案 A：信箱化 decode（去掉每层全同步）——**首选**
- 参照：`backend/` 的信箱 + `csrc/` 的 CPU↔GPU 通信。
- 做法：D2H 用 pinned 环缓冲 + `torch.musa.Event`，把「等 topk」改成「查上一个已完成的槽」；
  解码循环进 breakable 图（我们已有 backend）。
- 预期：`sync` 从 0.82 ms/层 降到 ~0.1–0.2 ms ⇒ bs=1 **56.5 → ~35 ms/步（≈28 tok/s）**；
  bs=4/16 收益更大（现在 80% 是 GPU 等待）。
- 风险：MUSA 事件/图捕获语义要逐条验证（我们踩过「捕获期不能分配」）。

### 方案 B：热专家池 + 规划器（按层分配、CPU/GPU 同时算完）
- 参照：`cache/`（每层不同槽数、弹性槽）+ `planner/`。
- 做法：已有 `expert_profile.py --emit-table` 生成 XTUP 表；把 `allocate_slots` 的目标函数从「贪心最大化命中」
  改为「minimize max(GPU_i, CPU_i)」；槽位格式建议 **MXFP4 packed 常驻显存**（17.7 MB/槽，
  我们已有 MXFP4→FP8 无损展开），比 FP8 槽（35.4 MB）多放一倍。
- 预算：80 GB 里 KV 之外的 ~40 GB ⇒ 每层 **~55 槽（MXFP4）**；XTier 用 35 槽就到 0.59–0.69 命中。
- 预期：命中率 >50%（用户目标），「等 CPU」从 0.82 ms/层 压到 0.3 以下。

### 方案 C：GPU2 当热专家池（异构第二卡）
- 参照：`docs/reports/2026-10-31-second-gpu-pool.md`（主卡未命中、第二卡有的专家由它算，结果经内存加回，无需 P2P）。
- 我们的机会：**GPU2 闲置**；S5000 无 P2P 也不影响这条路（他们同样不需要 P2P）。
- 预期：直接多出 ~40–70 GiB 的专家池 ⇒ 命中率大幅提高；代价是多一次 H2D/D2H（结果经主机内存）。
- 风险：MUSA 跨卡拷贝带宽要实测（PCIe 5.0 理论 60+ GB/s）。

### 方案 D：CPU 侧吃满带宽（绑核 + 锁页 + 大页 + 专家去重）
- 参照：`engine/`（绑核、锁页）+ 他们的 CPU 侧 330–350 µs / 8–9 专家。
- 现状：我们实测平台 600 GB/s，引擎只有 320（54%），14 个变体无差异 ⇒ 瓶颈在内层循环。
- 做法：专家去重（T=16 时 96 pair → ~60 专家）、`MADV_HUGEPAGE`、按 CCD 绑核（4–5 核/CCD 已够）。
- 预期：引擎 T=16 5.3 ms → ≤3.0 ms。

## 5. 不建议照抄的部分

| 项 | 原因 |
|---|---|
| `packs/` 里的 NVFP4 / FP8 / CUTLASS / FlashInfer b12x | CUDA-only，MUSA 没有对应内核；其中「按行数分档」的**思路**可借鉴，实现要重写 |
| 冷专家池（NVMe） | 我们 2.2 TB 内存放得下全部专家，纯增复杂度 |
| 未命中专家 GPU 代算（默认关） | 他们自己默认也是关的；等 A/B 落地后再评估 |
| 插件式「不改源码」 | 我们已经是 fork，且有既有补丁体系；风格差异不值得迁移 |

## 6. 建议的实施顺序

1. **B 的表与分配**（离线可完成）：`--emit-table` + 把分配目标改成 CPU/GPU 平衡 ⇒ 先拿到「每层多少槽、命中率多少」；
2. **A 的信箱**（离线可完成大部分）：pinned + event + 图捕获，先在 microbench 里量 `sync` 降幅；
3. **C 的 GPU2 池**（需要一次服务运行验证）；
4. **D 的 CPU 优化**（离线 microbench，目标 530 GB/s）。

> ⚠️ 三条纪律：任何一项都先过 micro bench/单测再合入；启停服务仅作里程碑验证；
> 引用 XTier 的数字必须注明「XTier 实测（RTX PRO 5000 + EPYC 9334）」，不得混作本机数据。

## 7. 一句话结论

XTier 的 decode 之所以比我们快一个量级，**不是因为它把 MoE 放进了显存**，而是因为：
①GPU 只算热专家并与 CPU 并行（等 CPU 仅占 18%）；②每层通信走信箱、无全同步；
③槽数由规划器按「CPU/GPU 同时算完」分配；④CPU 引擎绑核 + 锁页。
这四条我们在 MUSA 上都能复刻，其中 **①③④ 现在就能做，②是最大的单点收益**。
