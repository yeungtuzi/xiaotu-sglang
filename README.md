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
调度，GPU 常驻层数可配置。当前工作集中于冷 prefill；**decode 优化尚未开始**。

### 2.1 结果

口径：`T=8192`，CED 20 层 + `T=128` SWA 尾层回放，`--disable-radix-cache`，
每条请求断言 `cached_tokens == 0`。

| 配置 | tok/s | e2e | GPU 显存占用 / 剩余 |
|---|---:|---:|---:|
| 基线（修复数值正确性后） | 908.5 | 9.02 s | 34.0 / 46.0 GiB |
| 算法优化，零额外常驻 | 1,617 | 5.05 s | 33.9 / 46.1 GiB |
| **推荐：常驻 2 层** | **1,682** | 4.84 s | 50.75 / 29.25 GiB |
| 常驻 6 层（显存上限） | 1,739 | 4.71 s | 74.4 / 5.6 GiB |

推荐配置保留约 29 GiB 显存，可容纳 3.04 M token 的 KV cache（`4×512K` 以上）及 decode 工作区。

### 2.2 优化项（按收益排序）

1. **稀疏 MLA 改为两遍零溢出 kernel**：按索引整行 gather、`T_CHUNK=2048` 分块、
   online softmax，消除原单遍 kernel 的 128 KB 寄存器溢出，`sparse_mla` 812 → 366 ms。
   以 `HB=64` 将单 token 的 64 个 head 合并为一个 program，使 `Q@Kᵀ` 与 `P@V` 成为
   M=64 的张量核矩阵乘，为单点收益最大项。
2. **稠密 FP8 block-[32,32] 改用厂商 BF16 `F.linear`**：22–32 TFLOPS 的 Triton GEMM
   替换为 1,809 → 158 ms，同时规避 `M<64` 时 `num_stages=3` 的非法访存。
3. **mHC 算子融合**：融合 `mhc_post_split_h` 与单遍 `_row_rsqrt`，724 → 24 ms，
   峰值显存降低 2.68 GiB。
4. **MoE 计算与传输流水重构**：融合 FP8 量化与 SwiGLU clamp（`moe_gemm` 985 → 474 ms）；
   合并散播（`moe_scatter` 362 → 176 ms）；大专家整块 2D GEMM；`T=128` 尾层连续 DMA
   并将 chunk-0 传输藏入 Attention 计算。
5. **交错常驻编码器层**：常驻 `L=0,10` 两层（13.4 GiB），端到端 1.68×，并为 decode 预留显存。

### 2.3 正确性与稳定性

修复 8 处静默错误与 MUSA 非法访存，包括词表越界、`int8` 负偏移 LUT 查表（损坏 43% 权重）、
`float32` scale 按低字节零化（使 40 层 MoE 输出归零）、稀疏 indexer 的 0-stride gather 与
无界 topk、匿名 pinned memory 异步悬空指针等，记录于
[`MUSA_PERF_PITFALLS.md`](dev-docs/MUSA_PERF_PITFALLS.md) §26–§28。
全部验收请求 0 次非法访存、0 次 NaN，终态 `health=200`。

### 2.4 相关文档

[`dev-docs/DS41F_PREFILL_RESULT_V2.md`](dev-docs/DS41F_PREFILL_RESULT_V2.md)（结案报告，含逐项对账与回滚 tag）；
[`dev-docs/HANDOFF_2026-11-29_PREFILL.md`](dev-docs/HANDOFF_2026-11-29_PREFILL.md)（交接与下一步）。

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
| 6 | ds41f decode 未测 | 无基线数据 | 下一阶段目标，需先解决 `/generate` 的 wedge 风险 |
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
