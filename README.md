# xiaotu-sglang

面向摩尔线程 MTT S5000 的 SGLang 推理引擎分支，上游为 sglang-musa。引擎同时支持 CUDA 与 MUSA
后端；权重既可全驻留 GPU，也可按层在 GPU 与 CPU 之间调度。混合推理与显存管理方法引自同作者项目
[Xiaotu-LLM](https://github.com/yeungtuzi/Xiaotu-LLM)。

项目以两类部署形态作为验证案例：**案例一** 为单机双卡、权重全驻留 GPU 的典型 GPU 推理；
**案例二** 为单卡、权重分层的典型 GPU+CPU 混合推理。两者在硬件配置、内存策略与瓶颈结构上均不相同，
下文分别叙述。

文档索引与仓库结构见 §5。

---

## 1 案例一：qfn-mxfp4，权重全驻留 GPU（TP=2）

**配置**：`Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`，专家权重 MXFP4，其余 FP8，共 117 GB；
双卡 TP=2，权重全部常驻 GPU，全部计算在 GPU 上完成；MUSA 5.2.0 + MCCL 2.4.0，
开启 `--cuda-graph-backend-decode full`。基准口径见 [`dev-docs/BENCH_PROTOCOL.md`](dev-docs/BENCH_PROTOCOL.md)（§2 / §6：15K 载荷、
`max_tokens = min_tokens`、salt、warmup；解码按稳态窗口统计，不摊入预填等待）。

### 1.1 结果

**prefill（tok/s）**

| 载荷 | 非 MTP | MTP |
|---:|---:|---:|
| 1K | **2,145.0** | 1,842.2 |
| 4K | **3,328.0** | 3,041.0 |
| 16K | **3,731.8** | 3,448.0 |

**纯 decode（tok/s，边际法，扣除 prefill）**

| bs | 1 | 8 | 16 | 64 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 非 MTP | 18.5 | 66.2 | 178.0 | 337.2 | 567.8 | **695.6** | 578.7 |
| MTP draft4 | **31.0** | 102.8 | 109.4 | 225.7 | — | — | — |
| MTP draft2 | — | — | — | — | 238.3 | 289.9 | 257.8 |

正确性：ruler C1 = 0.0（非 MTP / MTP 均通过），语义闸门通过（真实源码续写为合法 Python）。

### 1.2 观察

1. MTP 仅在低并发有正收益：bs=1 时 18.5 → 31.0 tok/s；bs≥16 后 draft 开销超过收益，
   大并发场景应关闭 MTP。
2. 非 MTP 峰值出现在 bs=192（695.6 tok/s）；bs=256 回落至 578.7 tok/s，与调度拥塞和
   KV 分页相关，尚未定论。
3. **单流 decode 受限于 MCCL All-Reduce 固定延迟**。每步执行 147 次约 5 KB 的 all-reduce，
   当前栈实测 24.9 µs/次；该消息尺寸下纯数据搬运仅占 0.39%，单流吞吐由固定开销决定。
   MCCL 2.4.0 将固定项由 41.8 µs 降至 24.2 µs，但单流 decode 仍为 18.5 tok/s（关闭 AR 的
   上限为 26.98 tok/s），故该路径的进一步改进依赖 kernel 内通信（LSA / Window / DevComm），
   而非更换集合通信库版本。

### 1.3 相关文档

[`dev-docs/TECH_REPORT_2026-11-24.md`](dev-docs/TECH_REPORT_2026-11-24.md)（主技术报告）；
[`dev-docs/RESEARCH_MCCL_AR_2026-11-23.md`](dev-docs/RESEARCH_MCCL_AR_2026-11-23.md)（all-reduce
延迟-带宽分解与 `mccl.h` API 清点）。

---

## 2 案例二：ds41f，权重 GPU+CPU 混合（TP=1）

**配置**：`DeepSeek-V4.1-Flash-1017`，475 GiB，单卡。模型为 causal encoder-decoder：prompt
处理仅执行前 20 层，后 20 层参与 decode。权重无法全部驻留 80 GiB 显存，按层在 GPU 与 CPU 之间
调度。现已打通并实测 **冷 Prefill + Decode 全流程**：含自研 MP31 FP8 预填/GEMV、原生 4-bit MXFP4
GPU 热专家池、NUMA 本地化 CPU MoE 与 DSPARK 3 层 GPU 常驻草稿，同时完整保留 `4×512K`+ KV Cache
（`3.15M–4.66M` tokens）。

### 2.1 结果

**冷 Prefill（`T=8192`，CED 20 层 + `T=128` SWA 尾层回放，`--disable-radix-cache`，`cached_tokens == 0`）**

| 配置 | tok/s | e2e | GPU 显存占用 / 剩余 | 说明 |
|---|---:|---:|---:|---|
| 基线（修复数值正确性后） | 908.5 | 9.02 s | 34.0 / 46.0 GiB | `VALID_A`，`PINW=600` |
| 算法优化，零额外常驻 | 1,617 | 5.05 s | 33.9 / 46.1 GiB | `RES=0`，`PINW=600` |
| 历史推荐：常驻 2 层 | 1,682 | 4.84 s | 50.75 / 29.25 GiB | `RES=2`，`PINW=600`，`3.04M` KV |
| 常驻 6 层（显存上限） | 1,739 | 4.71 s | 74.4 / 5.6 GiB | `RES=6`，`PINW=600` |
| **最新（自研 FP8 + MXFP4 热池 + `PINW=300`）** | **1,839.7** | **4.453 s** | **74.9 / 5.1 GiB（峰值）** | `RES=0`，含 1,280-slot 热池 + 3L Draft，`4.66M` KV |

**在线 Decode 与全栈里程碑（`bench_decode_e2e.py`，128 tokens，`GPU1`，`RESIDENT_LAYERS=0`）**

| 里程碑 | 关键配置 | `full_token` KV 容量 | `BS=1` 均值 (`trials`) | `BS=4` 聚合均值 (`trials`) | `T=8192` 冷 Prefill |
|---|---|---:|---:|---:|---:|
| **Milestone A**（基线） | `BF16 Cache=1`，无热池，无 MTP，`PINW=200` | 3,153,664 | 16.25 tok/s (`[16.06, 16.45]`) | **44.24 tok/s** | 1,275.8 tok/s (`6.421s`) |
| **Milestone B**（非 MTP 最优） | 自研 FP8（`-10.52 GB`）+ FP8 640-slot + NUMA | 3,153,664 | **18.43 tok/s** (`[18.53, 18.32]`, `+13.4%`) | **43.74 tok/s**（峰值 `44.37`） | 1,314.4 tok/s (`6.233s`) |
| **Milestone C**（MTP FP8 Draft） | DSPARK `gamma=5` + FP8 480-slot + GPU Draft FP8 | 3,720,960 | 18.37 tok/s（代码 `22.52`, 散文 `14.22`） | 26.19 tok/s | 1,052.5 tok/s (`7.783s`) |
| **Milestone D**（MXFP4 全栈） | **MXFP4 1280-slot (`57.3%`) + MXFP4 Draft (`6.78 GB`) + `block_size=3`** | **4,660,224** | **21.76 tok/s (`[22.81, 20.72]`)** | **40.43 tok/s (`[39.60, 41.26]`)** | **1,839.7 tok/s (`4.453s`, `PINW=300`)** |

> 注：Milestone D 在热设置 `PIN_WEIGHTS_GB=300` 消除 40 层 LRU 颠簸后，Decode 复测 `BS=1` 均值 `18.32 tok/s`（`[21.30, 15.34]`）、`BS=4` 均值 `37.38 tok/s`（`[36.31, 38.45]`），Prefill 达 `1,833.7–1,839.7 tok/s`。

### 2.2 优化项（Prefill 阶段基石）

1. **稀疏 MLA 改为两遍零溢出 kernel**：按索引整行 gather、`T_CHUNK=2048` 分块、
   online softmax，消除原单遍 kernel 的 128 KB 寄存器溢出，`sparse_mla` 812 → 366 ms。
   以 `HB=64` 将单 token 的 64 个 head 合并为一个 program，使 `Q@Kᵀ` 与 `P@V` 成为
   M=64 的张量核矩阵乘，为单点收益最大项。
2. **稠密 FP8 block-[32,32] 改用厂商 BF16 `F.linear`（后升级为自研 FP8 路径，见 §2.3）**：将原 22–32 TFLOPS Triton GEMM 从 1,809 → 158 ms。
3. **mHC 算子融合**：融合 `mhc_post_split_h` 与单遍 `_row_rsqrt`，724 → 24 ms，
   峰值显存降低 2.68 GiB。
4. **MoE 计算与传输流水重构**：融合 FP8 量化与 SwiGLU clamp（`moe_gemm` 985 → 474 ms）；
   合并散播（`moe_scatter` 362 → 176 ms）；大专家整块 2D GEMM；`T=128` 尾层连续 DMA
   并将 chunk-0 传输藏入 Attention 计算。
5. **交错常驻编码器层 / 显存预算管理**：前期常驻 `L=0,10` 两层（13.4 GiB）；当前版本将其释放给 MXFP4 热池与 DSPARK 草稿（`RESIDENT_LAYERS=0`），在保留 `4×512K`+ KV 的同时兼顾 decode 与 prefill。

### 2.3 自上次 Prefill 结案以来的主要变更

1. **自研 MP31 FP8 Prefill + 原生 `M=1..8` FP8 Decode GEMV（消除 `10.52 GB` BF16 缓存）**：
   编写 MUTLASS `KernelTmeWarpSpecializedFastScaledAccum` + 原生 `.mu` 单遍激活量化 + `wq_b torch._scaled_mm`
   （`M=8192` 孤立 40 层密集投影 `243.3 ms`，比缓存 BF16 快 `15%`；单算子峰值 `603.3 TFLOPS`，较原版 Triton `w8a8_block_fp8` 快 `12.7×`）
   及图安全原生 Decode GEMV（`M=1` 从 `65.4 → 22.4 ms`），保留 `FAST_BLK32_PREFILL_FP8=0` / `FAST_BLK32_CACHE_BF16=1` 双级兜底。
2. **原生 4-bit MXFP4 GPU MoE 内核与 Hot-Pool v3（显存减半、`T>=2` 反超 FP8 Triton）**：
   采用 `2 KB` smem `float2 lut256` + `uint4` 合并加载 + E8M0 位移，将单专家显存从 `34.80 MiB` 压半至 **`17.95 MiB`**（`cos=1.000000`，最高 `537 GB/s`），支持 1,280-slot 多域热池（`22.4 GiB`，`57.3%` 命中率）；Hot-Pool v3 在 `HOT_EXPERTS_MAX_GPU=6:24` 下实现 GPU 命中与 CPU miss 异步并发，全命中跳过 CPU。
3. **严格 NUMA 本地化 CPU MoE**：新增 `avx512_bf16_vbmi_mr4nr4_numa` 变体，将缩放因子 `w13_g`/`w2_g` 按双路 EPYC socket 本地 `mbind` 消除跨 socket 访存，并内联 `M<=6` Phase C（数值 `max rel = 0.000e+00`，11/12 点更快）。
4. **DSPARK MTP GPU 常驻草稿与 Verify 优化**：3 层 `E=128` 草稿 MoE 全常驻 GPU 并直接捕获进 Draft MUSA Graph（MXFP4 下仅占 `6.78 GB`，`T=1` 3 层 `0.38 ms`），扩展 `FAST_DECODE_INDEXER` 至 `TARGET_VERIFY`，新增 `--cuda-graph-bs-decode 1 2 3 4` 修复 `bs=3` verify 填充触发的 `engram.py:398` 断言，并调优 `--speculative-dspark-block-size 3`。
5. **消除 40 层 Pinned Host LRU 颠簸与清洗越界 Prompt**：定位从 `1,600` 降到 `1,284 tok/s` 的主因为 `XTS_PIN_WEIGHTS_GB=200 < 268.8 GiB`（40 层权重总量）引发每轮淘汰 ~11 层并重复 `pin_memory()`；设为 `PIN_WEIGHTS_GB=300` 后冷 Prefill 恢复并刷新至 **`1,839.7 tok/s`**（另清洗 `/h/ids_20k.json` 5 个越界 token，消除假高吞吐）。

### 2.4 正确性与稳定性

修复 8 处静默错误与 MUSA 非法访存，包括词表越界、`int8` 负偏移 LUT 查表（损坏 43% 权重）、
`float32` scale 按低字节零化（使 40 层 MoE 输出归零）、稀疏 indexer 的 0-stride gather 与
无界 topk、匿名 pinned memory 异步悬空指针，以及热专家池 SwiGLU 上限对齐与 DSPARK `bs=3` verify 图对齐，记录于
[`MUSA_PERF_PITFALLS.md`](dev-docs/MUSA_PERF_PITFALLS.md) §26–§28。
全部验收请求 0 次非法访存、0 次 NaN，终态 `health=200`。

### 2.5 相关文档

- [`dev-docs/FP8_PREFILL_MUSA_MP31_REPORT.md`](dev-docs/FP8_PREFILL_MUSA_MP31_REPORT.md)（原版 MUSA FP8 Prefill 问题、自研 MP31 FP8 路径与在线复测结案报告）；
- [`dev-docs/DS41F_PREFILL_RESULT_V2.md`](dev-docs/DS41F_PREFILL_RESULT_V2.md)（Prefill 阶段结案报告，含逐项对账与回滚 tag）；
- [`dev-docs/HANDOFF_2026-11-29_PREFILL.md`](dev-docs/HANDOFF_2026-11-29_PREFILL.md)（Prefill 阶段交接笔记）。

---

## 3 平台实测事实

| 项 | 实测值 | 来源 |
|---|---:|---|
| FP8 峰值 | 1,000 TFLOPS（厂商标称） | 厂商规格 |
| 厂商 FP8 GEMM（4096³） | 703 TFLOPS（峰值 70%） | `probe/fp8_orient.py` |
| 厂商 BF16 GEMM | 374–397 TFLOPS | 同上 |
| BF16 GEMV 带宽 | 1,278–1,297 GB/s | `probe/fp8_bw.py` |
| Triton `tl.dot` bf16 / fp8 | 90–95 / 74 TFLOPS（均发 SQMMA） | `probe/tdot_sweep.py` |
| Triton fp8 + `num_stages≥3` | 非法访存（后端缺陷） | 同上 |
| MXFP4→FP8 LUT 展开 | 0 误差（6,553,600 元素） | `probe/fp8_expand.py` |
| MUSA 图捕获 | 不支持捕获期分配；零分配可用，48 层算子链 2.90× | `probe/gcap_poc.py` |
| 自研 MP31 FP8 Prefill | `wq_b 603.3 TFLOPS`（较原版 Triton `w8a8_block_fp8` 快 `12.7×`），省 `10.52 GB` 显存 | `tools/fp8_prefill_gemm.py` |
| 原生 MXFP4 GPU MoE | `17.95 MiB/专家`（省半显存），`537 GB/s`（`T=6,K=6`），`cos=1.000000` | `tools/csrc/mp31_mxfp4_moe.mu` |

结论：硬件算力与带宽充足，瓶颈位于通信延迟、显存容量与 kernel 实现，而非器件规格。

---

## 4 开放问题

| # | 问题 | 影响 | 处置 |
|---|---|---|---|
| 1 | 厂商 pip 源对本机返回 403 | 无法获取 `sglang-kernel` / `MATE` / `TileLang` 的 5.2 官方 wheel | 沿用源码编译 + 可选依赖方案 |
| 2 | `mate` / `compressed_tensors` / FA3 / `deep_gemm` 未安装 | 多模态、DeepGEMM、biased-grouped-topk 路径不可用 | `tools/patch_optional_*.py` 缺失即跳过 |
| 3 | MTLink 未承载数据 | 16 MB all-reduce 实测 563 µs（31 GB/s），PCIe 5.0 x16 为实际通路 | 需厂商确认 MT2 链路行为 |
| 4 | kernel 内通信未验证 | LSA / Window / DevComm 头文件已具备（`mcclCommRegister` / `mcclWinGetUserPtr` 等） | 单流 decode 的下一改进方向 |
| 5 | MTP 大并发退化 | bs≥16 时较非 MTP 慢 14%–33% | 按并发自适应开关（bs≤8 开） |
| 6 | ds41f decode 距离 `50 / 150 tok/s` 目标仍有差距 | 已打通全流程：非 MTP `BS=1 18.43 / BS=4 43.74 tok/s`，MTP 达 `BS=1 21.76 / BS=4 40.43 tok/s` | 继续压缩冷专家 CPU 带宽（`~40 ms/步` 瓶颈）并优化 verify 动态宽度与前缀热表匹配度 |
| 7 | 并发 decode 在 bs=256 回落 | 578.7 vs bs=192 的 695.6 tok/s | 排查 KV 分页、图 bucket 与调度拥塞 |

---

## 5 仓库结构

| 路径 | 内容 |
|---|---|
| `src/` | 引擎源码（SGLang 分支） |
| `patches/` | 对上游的 diff 与新增文件 |
| `probe/` | 独立探针：精度、带宽、图捕获、kernel 原型 |
| `tools/` | 构建、启动、基准脚本（`launch52.sh`、`run52.sh`、`bench_bs.py`、`ruler.py` 等） |
| [`AGENTS.md`](AGENTS.md) | 项目约定、环境事实、方法纪律、运维纪律 |
| [`dev-docs/JOURNAL.md`](dev-docs/JOURNAL.md) | 逐轮实验日志 |
| [`dev-docs/HISTORY.md`](dev-docs/HISTORY.md) | 历史基线、MUSA 5.2 升级过程、已推翻结论 |
| [`dev-docs/MUSA_PERF_PITFALLS.md`](dev-docs/MUSA_PERF_PITFALLS.md) | MUSA / torch_musa / Triton-MUSA 实测问题清单 |
| [`dev-docs/repro/`](dev-docs/repro/) | 可复现实验脚本（`mccl_bench_thr.c`、`p2p_copy.py`、`h2d_bw.py` 等） |
