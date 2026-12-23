# xiaotu-sglang

面向摩尔线程 MTT S5000（`MP31`）与 **MTT M1000（`MP22`）** 的 SGLang 推理引擎分支，上游为 sglang-musa。引擎同时支持 CUDA 与 MUSA
后端（MUSA 后端运行时自动检测 `MP31` / `MP22` 架构及统一内存特性）；权重既可全驻留 GPU，也可按层在 GPU 与 CPU 之间调度。混合推理与显存管理方法引自同作者项目
[Xiaotu-LLM](https://github.com/yeungtuzi/Xiaotu-LLM)。

> **新增平台与模型支持**：支持 **MTT M1000（`MP22`）** 平台（aarch64 统一内存架构），并在 **CUDA / MTT M1000 / MTT S5000（`MP31`）** 全线适配官方未修改版 **`Qwen4-35B-A3B-NVFP4`**（含原生 `libmusa_nvfp4_moe.so` 融合算子、128 分片 PLE Pinned/Mmap 零拷贝加载、QSA 稀疏注意力及 S5000/M1000 自动检测；M1000 详见 [`musa/m1000/M1000_COMPAT_REPORT.md`](musa/m1000/M1000_COMPAT_REPORT.md) 与 [`musa/m1000/launch_qwen4_nvfp4.sh`](musa/m1000/launch_qwen4_nvfp4.sh)；MTT S5000 单卡实测 Decode `bs=1` `41.6–42.0 tok/s`、`bs=8` `95.7 tok/s`、Prefill `~2.1k tok/s`，详见 [`dev-docs/QWEN4_NVFP4_S5000_REPORT_2026-12-04.md`](dev-docs/QWEN4_NVFP4_S5000_REPORT_2026-12-04.md)）。

> **最近更新**：
> - **单卡 NVIDIA A100 PCIe 40GB（`sm_80`）`Qwen4-35B-A3B-NVFP4` 优化提速**：NEXTN MTP（`steps=3, draft=4`）+ 私有 NVFP4 W4A16 Draft `lm_head` & MTP 专家 + 选择性 FP8-Marlin 大稠密投影/Target `lm_head` + 自研 Direct Paged QSA 稀疏注意力 Decode 内核（支持 **BF16 与原生 SM80 `fp8_e4m3`/`fp8_e5m2` KV**）：
>   - **16 并发 `256K` BF16 KV 态**：保持 `~256K`（`261,760`）BF16 KV Cache，实测 **Prefill 10.1k–12.6k tok/s**、**单流 Decode 179–241 tok/s**、**`bs=8` 并发聚合 Decode 981 tok/s**；
>   - **4 并发 `4×256K`（`1M`）FP8 KV 态**：启用原生 `fp8_e4m3` KV 池（`1,048,576` tokens，单请求最高 `256K`，超出 4 并发自动排队），实测 **17.2K 多块 Prefill 10.8k tok/s**、**单流 Decode 162–223 tok/s**、**`bs=4` 满并发聚合 `559 tok/s`**，详见 [`cuda/a100/SM80_QWEN4_OPTIMIZATION_REPORT.md`](cuda/a100/SM80_QWEN4_OPTIMIZATION_REPORT.md) 与 [`cuda/a100/launch_a100_gpu0_aux.sh`](cuda/a100/launch_a100_gpu0_aux.sh)。
> - **NVIDIA Jetson AGX Thor（`sm_110`）`Qwen4-35B-A3B-NVFP4` 优化**：PLE 放 SSD（mmap 2 GiB RSS 上限）+ Rowwise FP8 稠密层/Target `lm_head` + NVFP4 W4A16 Draft `lm_head` + MXFP8 HC Mix + FlashInfer BF16 GDN（MTP NEXTN），实测 **Prefill ~3,700 tok/s**、**单流 Decode 70–100 tok/s**（`bs=2` 并发聚合 `98.2 tok/s`，系统保留 `~69–70 GiB` 可用内存），详见 [`cuda/thor/SM110_OPTIMIZATION_REPORT.md`](cuda/thor/SM110_OPTIMIZATION_REPORT.md) 与 [`cuda/thor/run_qwen4.sh`](cuda/thor/run_qwen4.sh)。

项目以三类部署形态作为验证案例：**案例一** 为 MUSA 单机多卡（TP=2 / TP=4）、权重全驻留 GPU 的典型 GPU 推理；
**案例二** 为 MUSA 单卡、权重分层的典型 GPU+CPU 混合推理；**案例三** 为 `2× NVIDIA A100 PCIe 40GB`
CUDA 后端上同款 `ds41f` 模型的 TP=2 混合推理参照，用以印证本项目在同一引擎代码库上同时支持
**MUSA 与 CUDA** 双后端。三者在硬件配置、内存策略与瓶颈结构上均不相同，下文分别叙述。

安装与复现指南（含上游 `sglang-musa` 依赖说明与案例二 `xiaotu-moe` 构建接入）见 [`INSTALL.md`](INSTALL.md)；文档索引与仓库结构见 §6。

---

## 1 案例一：qfn-mxfp4，权重全驻留 GPU（TP=2 / TP=4）

**配置**：`Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`，专家权重 MXFP4，其余 FP8，共 117 GB；
支持双卡 TP=2（GPU0–1）与四卡 TP=4（GPU0–3），权重全部常驻 GPU，全部计算在 GPU 上完成；MUSA 5.2.0 + MCCL 2.4.0（2.30.4 设备端 API），
开启 `--cuda-graph-backend-decode full`（覆盖 `bs=1..256`）、Triton FP8 `num_stages=1` IMA 修复、
Overlap WAR 栅栏与自研 MP31 MXFP4 MoE / FP8 & BF16 GEMV / HC Fused / Multi-row QSA / LSA AR 算子。
TP=4 自适应 MTP 额外启用三档 256B 对齐 Wide LSA AR（`<= 245,760 B` 覆盖 `bs<=48`，超出回退 MCCL）与 `QFNMX_QSA_EXTEND_GRAPH=0`。
对比基准（同一环境实测）：Prefill 与单流 `4K+128` 见 [`musa/tools/bench.py`](musa/tools/bench.py)（TP=2：`warmup + 5` 轮去极值均值；TP=4：`1024+16` x3、`4096+128` x3、`16384+16` x2 `warmup +` 均值），
并发纯解码见 [`musa/tools/bench_bs.py`](musa/tools/bench_bs.py)（`data/ids_src.json`，`n=512, new=128, base=64` 边际法，扣除 prefill；长距口径参见 [`dev-docs/BENCH_PROTOCOL.md`](dev-docs/BENCH_PROTOCOL.md)）。

### 1.1 结果

**prefill（`tok/s`）**

| 载荷 | TP=2 非 MTP | TP=2 自适应 MTP（`3→1→0`） | TP=4 非 MTP（LSA `<=64 KB`） | TP=4 自适应 MTP（Wide LSA `<=240 KB`） |
|---:|---:|---:|---:|---:|
| 1K | 2,351.7 | 2,124.5 | **2,904.3** | 2,591.3 |
| 4K | 3,573.1 | 3,413.3 | **5,302.5** | 4,974.5 |
| 16K | 3,997.8 | 3,831.6 | **5,838.3** | 5,495.9 |

> 单流长上下文：
> - **TP=2 `4096+128`**（5 轮去极值均值）：非 MTP Decode **`35.81 tok/s`**（Prefill `3,611.2`），自适应 MTP Decode **`52.80 tok/s`**（`+47.4%`，Prefill `3,424.4`；固定 `steps=3` 为 `52.41`）。
> - **TP=4 `4096+128`**：关闭 LSA（`LSA=0`）非 MTP Decode `33.48 tok/s`（Prefill `5,346.1`）；开启 LSA（`<=64 KB`）非 MTP Decode `38.46 tok/s`（Prefill `5,302.5`）；**自适应 MTP + Wide LSA Decode 达 `62.95 tok/s`**（较 TP=4 非 MTP **`+63.7%`**，较 TP=2 自适应 MTP **`+19.2%`**，Prefill `4,974.5`）。
> - **TP=4 `16384+16`**：非 MTP Decode `36.30 tok/s`，**自适应 MTP + Wide LSA Decode 达 `67.93 tok/s`**（**`+87.1%`**）；压测回降后单流 `512+128` Decode 为 `56.00 tok/s`（Prefill `1,548.5`）。`1024+16` Decode 为 `40.90`（非 MTP）vs `37.60 tok/s`（自适应 MTP，受限于仅生成 16 个 token 的首几步流式计时开销）。

**纯 decode（`tok/s`，`n=512, new=128, base=64` 边际法，扣除 prefill）**

| bs | 1 | 8 | 16 | 32 | 48 | 64 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TP=2 非 MTP | 38.5 | 144.9 | 198.3 | 306.7 | — | 381.4 | 682.0 | 729.6 | 909.0 |
| TP=2 自适应 MTP（`3→1→0`） | **63.1** | 191.6 | 220.1 | 346.0 | — | 419.8 | 710.0 | 797.6 | 988.0 |
| TP=4 非 MTP（`LSA=0`） | 36.3 | 170.9 | 228.1* | 310.1 | — | **529.7** | — | — | — |
| TP=4 非 MTP（LSA `<=64 KB`） | 43.0 | 181.3 | 192.7 | 340.7 | **480.3** | 501.2 | **883.7** | 965.5 | 1,166.0 |
| **TP=4 自适应 MTP + Wide LSA（`<=240 KB`）** | 57.4 | **205.0** | **270.6** | **453.7** | 444.2 | 472.1 | 820.5 | **1,034.6** | **1,253.3** |

> TP=2 服务日志并发窗口中位解码吞吐（`decode_graph_true=100%`，`LOG_ERROR_COUNT=0`）：非 MTP `bs=256` 达 `996.5 tok/s`；自适应 MTP `bs=256` 达 `1,096.3 tok/s`（端到端 `total tok/s` 见 [`dev-docs/QFN_TP2_MTP_ADAPTIVE_REPORT_2026-12-03.md`](dev-docs/QFN_TP2_MTP_ADAPTIVE_REPORT_2026-12-03.md) §5）。
>
> TP=4 自适应 MTP 端到端 `total tok/s`（`bs=1..256`）：`54.4 / 167.4 / 227.5 / 353.2 / 376.2 / 416.5 / 607.1 / 715.4 / 786.4`（各并发实测 `accept len`：`bs=1` `4.00`、`bs=8` `2.88–3.50`、`bs=16` `1.75–1.94`、`bs=32` `1.72–1.78`、`bs>=48` 回退 `1.00`）。*注：TP=4 非 MTP（`LSA=0`）`bs=16` 为早期 MoE BM 配置修复前数据。
>
> 正确性：
> - **TP=2**：`ruler` `C1=C2=C3_50=C3_59=0.0`（非 MTP 与自适应 MTP 压测前后及从 `bs=256 steps=0` 回切 `bs=1 steps=3` 后均 PASS）；`cmp_truth` vs W3 `mean_abs_lp_diff = 0.00000`；`semgate` 通过（真实源码续写为合法 Python）。
> - **TP=4**：`PPL(512) = 2.047598`（压测前后及非 MTP 均一致）；19 档长度（`L=12..127`，每档 10 轮）`C1` 全部 `diff_runs=0/9, max_diff=0.000e+00`；`ruler --len 51 60` `C1=0.0, C2=0.0, C3_50=4.957e-5, C3_59=1.367e-3`（与 TP=4 非 MTP 一致）；`semgate` 与 `L=16/24` 续写均连贯；服务全程零异常、零 `[QFNMX_LSA_AR] runtime fallback` 与零 watchdog 超时。

### 1.2 观察

1. **三档 BS 自适应 MTP（[`musa/tools/qfn_tp2_adaptive_mtp.json`](musa/tools/qfn_tp2_adaptive_mtp.json)）消除高并发退化并覆盖 `bs=1..256`**：
   - `bs < 16` 启用 `steps=3`（TP=2 `bs=1` 边际 `38.5 → 63.1 tok/s`，`4096+128` `35.81 → 52.80 tok/s`）；
   - `16 <= bs < 48` 切至 `steps=1`（规避 `steps=3` 在 `bs=16` 起因 `M=64 > QSA_PACK_MAXM=32` 导致的 `-4.3%~-8.8%` 负收益，稳住净加速）；
   - `bs >= 48` 动态降为 `steps=0` 并走原地 GDN 解码 + 跳过 `draft_extend`，将 `mamba_spec_state_size` 上限由 `256` 剪枝为 `32`（`intermediate_ssm` 由 `~54.8 GB` 降至 `6.96 GB`），在 `bs=64..256` 全档保持高并发吞吐。
2. **原 `bs=256` 回落已解决**：早期 `musa/tools/run52.sh` 使用 `--cuda-graph-max-bs-decode 192` 导致 `bs=256` 回退 eager（曾由 `695.6` 跌至 `578.7 tok/s`）；将 `256` 纳入 `--cuda-graph-bs-decode` 后，TP=2（`909.0 / 988.0 tok/s`）与 TP=4（`1,166.0 / 1,253.3 tok/s`）均随并发单调上升，不再回落。
3. **单流 decode 仍主要受限于片间通信与内核发射串联**：早期干净栈上每步执行 147 次约 5 KB 的 all-reduce（MCCL 2.4.0 约 24.2 µs/次，纯数据搬运占 0.39%，关闭 AR 上限曾为 26.98 vs 18.5 tok/s）；叠加本轮算子优化后非 MTP 单流升至 `35.81–38.5 tok/s`、MTP 升至 `52.80–63.1 tok/s`。
4. **TP=4 下 MCCL AllReduce 延迟制约、256B 对齐三档 LSA 扩展与图挂死根治**：
   - 4 卡条件下 MCCL 2.30.4 在 `5–240 KB`（`1..48` tokens）每步 98 次 AllReduce 固定延迟高达 `40.48–53.53 µs/AR`，致使关闭 LSA 时 TP=4 单流反比 TP=2 慢（`33.48` vs `35.81 tok/s`，`bs=1` `36.3` vs `38.5`）。
   - 将自研 `libqfnmx_lsa_ar.so` 扩展为**三档 1-shot 256B Cacheline 不交叠切片**（`<=10 KB` `Grid=2`，`10–64 KB` `Grid=8`，`64–240 KB` `Grid=64` + `__threadfence_system()`；`>240 KB` 回退 MCCL）：修复了非 4 倍数 token 长度（如 `L=13/17/31/33`）相邻 CTA 共享 L2 cacheline 写入导致的 C1 竞态后，Graph-98 4 卡延迟全面压降至 **`12.18–37.18 µs/AR`**（较 MCCL 2.30.4 快 **`1.21×–3.63×`**，2 卡 `8.96–24.07 µs/AR`），98 连发未对齐/标量尾压测与 200 轮压测均 `0` 误差。
   - **修复 TP=4 `bs=32` 挂死并验证四卡收益**：`SIGABRT` 栈显示 4 卡阻塞于 `eagle_utils.py:858` WAR 栅栏等待前序图执行；关闭 `QFNMX_QSA_EXTEND_GRAPH=0` 后彻底消除挂死并覆盖 `bs=1..256` 全程稳定。相比 TP=2，TP=4 在 `16K` Prefill 提升 **`+46.0%`**（`5,838.3` vs `3,997.8 tok/s`），`4K+128` 与 `16K` 单流 Decode 达 **`62.95 / 67.93 tok/s`**，中并发 `bs=16/32` 较 TP=2 自适应 MTP 提升 **`+22.9%` / `+31.1%`**、高并发 `bs=256` 达 **`1,253.3 tok/s`**（`+26.9%`）。

### 1.3 相关文档

[`dev-docs/QFN_TP2_MTP_ADAPTIVE_REPORT_2026-12-03.md`](dev-docs/QFN_TP2_MTP_ADAPTIVE_REPORT_2026-12-03.md)（TP=2 + MTP 修复、全并发交叉扫描与 `bs=1..256` 自适应报告）；
[`INSTALL.md`](INSTALL.md)（环境组装、MP31 算子与 `xiaotu-moe` 编译部署指南）；
[`dev-docs/TECH_REPORT_2026-11-24.md`](dev-docs/TECH_REPORT_2026-11-24.md)（早期阶段技术报告）；
[`dev-docs/RESEARCH_MCCL_AR_2026-11-23.md`](dev-docs/RESEARCH_MCCL_AR_2026-11-23.md)（all-reduce 延迟-带宽分解与 `mccl.h` API 清点）；
[`dev-docs/MCCL_LSA_ALLREDUCE_VENDOR_REPORT_2026-12-03.md`](dev-docs/MCCL_LSA_ALLREDUCE_VENDOR_REPORT_2026-12-03.md)（MTT S5000 MCCL 2.30.4 与自研 LSA All-Reduce 对比及原厂优化建议报告）。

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

## 3 案例三：ds41f，2× A100 PCIe 40GB CUDA 参照（TP=2）

作为本项目同时支持 MUSA 与 CUDA 后端的跨平台参照，在同一 `DeepSeek-V4.1-Flash-1017` 权重（`40` 目标 MoE 层 + `3` 层 DSPARK 草稿 + 双 host Engram 大表）下，于 `2× NVIDIA A100-PCIE-40GB`（SM80、`TP=2` on `GPU1+GPU2`、PCIe 4.0 x16，`GPU0` 零占用）+ 双路 AMD EPYC 9654 平台实测端到端混合推理：

**配置**：`GCC 16.2.0 -march=znver4` 隔离构建 `xiaotu-moe`（`avx512_bf16_vbmi` + AVX512-VNNI W4A8 ALIGN，每 rank 专核负责 H2D、余 `95` 核并行计算，TP=2 共 `190` 核）；SM80 原生 BF16 宽度 4-bit MXFP4 CUDA 算子（Large-M Tensor Core Prefill + Small-M Split-K Decode）；`0.840 GiB/rank` 零暂存 Row-Major Tile-Ring；预热标定半静态 CPU+GPU Co-Prefill；严格 **4-bit MXFP4** GPU 热专家池（XTUP 预热填充 `36 slots/layer = 12.607 GiB/rank`、`8.96 MiB/expert`）+ 3 层 GPU Marlin 草稿（`3 × 1,147.50 MiB`）+ `full_token = 2,510,848`（`4.78 × 512K` KV）；三档 BS 自适应动态 DSPARK（`RaggedVerifyMode.COMPACT`，18 档 token CUDA Graph）；多线程 `O_DIRECT` Engram 极速加载与 `loader` 去重暂存（目标权重加载 `1,706.55 s → 343–451 s`，保持每 rank `96,678 MiB` THP 大页常驻）。

### 3.1 结果

**冷 Prefill 对比（`cached_tokens == 0`，`:8700`）**

| 载荷 | SM80 基线 | `Xiaotu-LLM` TP=2 参照 | **`xiaotu-sglang` CUDA 优化栈** | 加速比 |
|---:|---:|---:|---:|---|
| 1K | `165.57 tok/s` (`6.15 s`) | — | **`805.87 tok/s`** (`1.34 s`) | **`4.87×`** vs 基线 |
| 4K | `530.63 tok/s` (`7.62 s`) | — | **`1,812.10 tok/s`** (`2.27 s`) | **`3.42×`** vs 基线 |
| 8K | `629.48 tok/s` (`13.74 s`) | — | **`2,520.73 tok/s`** (`3.20 s`) | **`4.00×`** vs 基线 |
| 16K | `760.50 tok/s` (`21.38 s`) | `1,190 tok/s` (`~15K, C=1`) | **`2,515.17 tok/s`** (`6.25 s`) | **`3.31×`** vs 基线 / **`2.11×`** vs `Xiaotu-LLM` |

**Decode 性能与步时对比（BS 自适应动态 DSPARK：`BS 1–2→k=6`, `BS 3–7→k=4`, `BS≥8→k=1 bypass`）**

| 并发 | SM80 基线 | `Xiaotu-LLM` TP=2 (`v0.2.8` / `README`) | **`xiaotu-sglang` CUDA (`bench_opt_v2_dynamic`)** | **实测步时 (`ms/step`)** |
|---:|---:|---|---|---|
| **BS=1** | `33.39 tok/s` | `79.8–81.3 ms/step`，`48.1–68.6 tok/s` | **`44.98 tok/s`**（`opt_full` `50.16 tok/s`） | **`56.59 ms/step`**（`1.41×` 快于 `Xiaotu-LLM PIN`） |
| **BS=2** | — | `108.2–113.2 ms/step`，`70.8–77.7 tok/s` | **`65.04 tok/s`** 聚合（`33.98`/流） | **`79.00 ms/step`**（`1.37×` 快于 `Xiaotu-LLM PIN`） |
| **BS=4** | `87.10 tok/s` | `160.8–188.1 ms/step`，`79.6–84.4 tok/s` | **`100.86 tok/s`** 聚合（`91.71` wall） | **`92.38 ms/step`**（`1.74×–2.04×` 快于 `Xiaotu-LLM`） |
| **BS=8** | — | — | **`129.32 tok/s`** 聚合（峰值窗口 `159.01 tok/s`） | **`61.86–63.52 ms/step`**（低于 `Xiaotu-LLM BS=1` 步时） |

> 正确性与运维验证：`GPU0` 单元测试 `Tests 1–4k` 全通过；在线精度套件（`health=200`、未鉴权 `/v1/models=401`、factual/math/code/stream/tool_call）全通过；`BS=8 → BS=1` 回切压测（`108.50 / 51.72 tok/s` E2E）草稿 KV 状态保持同步、输出连贯无乱码。

### 3.2 相关文档

- [`dev-docs/A100_DEPLOY_AND_PERF_REPORT.md`](dev-docs/A100_DEPLOY_AND_PERF_REPORT.md)（A100 SM80 CUDA 部署、优化拆解、完整对账表与运维手册）；
- [`dev-docs/HARDWARE_TUNING_GUIDE.md`](dev-docs/HARDWARE_TUNING_GUIDE.md)（**硬件特化参数全表与换机/换权重重标定手册**——`THREADS` / `SPIN_IDLE_US` / `NUMA H2D` / `SHARD_HUGEPAGE` / 显存预算 / `XTUP v2` / `TP` 拓扑）；
- [`cuda/a100/launch_a100_ds41f.sh`](cuda/a100/launch_a100_ds41f.sh)、[`cuda/a100/deploy_a100.py`](cuda/a100/deploy_a100.py)（A100 一键补丁同步与生产启动脚本；`2026-12-18 DS41F-1214` 已升级 Phase 1–3 优化：`c1_prose_t06=36.13`、`c4_t06=88.48 tok/s`、46 槽注水热池、XTUP v2、`XIAOTU_MOE_SPIN_IDLE_US=2000`）。

---

## 4 平台实测事实（MUSA MTT S5000）

| 项 | 实测值 | 来源 |
|---|---:|---|
| FP8 峰值 | 1,000 TFLOPS（厂商标称） | 厂商规格 |
| 厂商 FP8 GEMM（4096³） | 703 TFLOPS（峰值 70%） | `musa/probe/fp8_orient.py` |
| 厂商 BF16 GEMM | 374–397 TFLOPS | 同上 |
| BF16 GEMV 带宽 | 1,278–1,297 GB/s | `musa/probe/fp8_bw.py` |
| Triton `tl.dot` bf16 / fp8 | 90–95 / 74 TFLOPS（均发 SQMMA） | `musa/probe/tdot_sweep.py` |
| Triton fp8 + `num_stages≥3` | 非法访存（后端缺陷） | 同上 |
| MXFP4→FP8 LUT 展开 | 0 误差（6,553,600 元素） | `musa/probe/fp8_expand.py` |
| MUSA 图捕获 | 不支持捕获期分配；零分配可用，48 层算子链 2.90× | `musa/probe/gcap_poc.py` |
| 自研 MP31 FP8 Prefill | `wq_b 603.3 TFLOPS`（较原版 Triton `w8a8_block_fp8` 快 `12.7×`），省 `10.52 GB` 显存 | `musa/tools/fp8_prefill_gemm.py` |
| 原生 MXFP4 GPU MoE | `17.95 MiB/专家`（省半显存），`537 GB/s`（`T=6,K=6`），`cos=1.000000` | `musa/tools/csrc/mp31_mxfp4_moe.mu` |

结论：硬件算力与带宽充足，瓶颈位于通信延迟、显存容量与 kernel 实现，而非器件规格。

---

## 5 开放问题

| # | 问题 | 影响 | 处置 |
|---|---|---|---|
| 1 | 厂商 pip 源对本机返回 403 | 无法获取 `sglang-kernel` / `MATE` / `TileLang` 的 5.2 官方 wheel | 沿用源码编译 + 可选依赖方案 |
| 2 | `mate` / `compressed_tensors` / FA3 / `deep_gemm` 未安装 | 多模态、DeepGEMM、biased-grouped-topk 路径不可用 | `musa/tools/patch_optional_*.py` 缺失即跳过 |
| 3 | MTLink 未承载数据 | 16 MB all-reduce 实测 563 µs（31 GB/s），PCIe 5.0 x16 为实际通路 | 需厂商确认 MT2 链路行为 |
| 4 | kernel 内通信未验证 | LSA / Window / DevComm 头文件已具备（`mcclCommRegister` / `mcclWinGetUserPtr` 等） | 单流 decode 的下一改进方向 |
| 5 | MTP 大并发退化 | 未开自适应时 `steps=3` 在 `bs≥16` 转负；`4K bs≥48` 时 `steps=1` 亦转负 | **已通过 `--speculative-adaptive` 扫描并锁定三档策略**（[`musa/tools/qfn_tp2_adaptive_mtp.json`](musa/tools/qfn_tp2_adaptive_mtp.json)：`bs<16→3`, `16≤bs<48→1`, `bs≥48→0`，见 [`dev-docs/QFN_TP2_MTP_ADAPTIVE_REPORT_2026-12-03.md`](dev-docs/QFN_TP2_MTP_ADAPTIVE_REPORT_2026-12-03.md)） |
| 6 | ds41f decode 距离 `50 / 150 tok/s` 目标仍有差距 | 已打通全流程：非 MTP `BS=1 18.43 / BS=4 43.74 tok/s`，MTP 达 `BS=1 21.76 / BS=4 40.43 tok/s` | 继续压缩冷专家 CPU 带宽（`~40 ms/步` 瓶颈）并优化 verify 动态宽度与前缀热表匹配度；据 `xiaotu-llm` 经验，在 EPYC 9T34 (Zen 4) 上使用 `gcc/g++ 16 + -march=znver4` 编译 `xiaotu-moe` CPU 引擎可获额外 ~3% 收益（当前宿主机仅装 `gcc-11/12`，后续升级工具链时重编验证） |
| 7 | 并发 decode 在 bs=256 回落 | 原 `bs=256` 相对 `192` 回落（578.7 vs 695.6 tok/s） | **已解决**：原 `musa/tools/run52.sh` `--cuda-graph-max-bs-decode 192` 导致 `bs=256` 回退 eager；纳入 `--cuda-graph-bs-decode ... 256` 后，非 MTP / 自适应 MTP 分别提升至 `909.0 / 988.0 tok/s` |

---

## 6 仓库结构（方案 B：单仓解耦 Monorepo）

| 路径 | 内容 |
|---|---|
| [`INSTALL.md`](INSTALL.md) | 安装与复现指南（`sglang-musa` 基线叠加、MP31 `.mu` 编译与 `xiaotu-moe` 构建接入） |
| [`cuda/`](cuda/README.md) | NVIDIA CUDA 后端总目录（含独立 `pyproject.toml` 与 [`cuda/AGENTS.md`](cuda/AGENTS.md)） |
| `cuda/a100/` | CUDA SM80（A100）独立优化栈：4-bit MXFP4 CUDA 算子、`O_DIRECT` 加载、自适应 DSPARK 补丁与 `deploy_a100.py` |
| `cuda/sm120/` | CUDA SM120（RTX PRO 6000）整层混合卸载与 Colab 脚本 |
| `cuda/thor/` | NVIDIA Jetson AGX Thor（`sm_110`）`Qwen4-35B-A3B-NVFP4` 优化栈与报告（[`SM110_OPTIMIZATION_REPORT.md`](cuda/thor/SM110_OPTIMIZATION_REPORT.md)） |
| [`musa/`](musa/README.md) | 摩尔线程 MUSA 后端总目录（含 [`musa/AGENTS.md`](musa/AGENTS.md)） |
| `musa/src/` | `sglang-musa` 引擎源码 overlay |
| `musa/m1000/` | MTT M1000（`MP22`）平台适配与兼容报告（[`M1000_COMPAT_REPORT.md`](musa/m1000/M1000_COMPAT_REPORT.md)）、`Qwen4-35B-A3B-NVFP4` overlay 构建与启动 |
| `musa/patches/` | 对上游 `sglang-musa` 的 diff 与新增文件（含 `musa_graph_alloc/`） |
| `musa/probe/` | 独立探针：精度、带宽、图捕获、kernel 原型 |
| `musa/tools/` | MUSA 构建（`build_musa_so.sh`）、启动、基准脚本（`launch52.sh`、`run52.sh`、`bench_bs.py`、`ruler.py` 等） |
| [`common/`](common/README.md) | 跨后端共享：4 个 GPU 无关 SGLang 补丁器（`common/patches/`）及双上游网关/粘性路由（`common/deploy/`） |
| `tests/` | 覆盖 `cuda/`、`musa/`、`common/` 的离线单元测试套件 |
| [`dev-docs/QWEN4_NVFP4_S5000_REPORT_2026-12-04.md`](dev-docs/QWEN4_NVFP4_S5000_REPORT_2026-12-04.md) | 官方版 `Qwen4-35B-A3B-NVFP4` 在 MTT S5000 GPU 4（`MP31`）适配、补丁脚本（[`musa/tools/patch_sglang_qwen4_s5000.py`](musa/tools/patch_sglang_qwen4_s5000.py)）、启动与实测报告（[`musa/tools/run52_qwen4_nvfp4_gpu4.sh`](musa/tools/run52_qwen4_nvfp4_gpu4.sh)） |
| [`dev-docs/A100_DEPLOY_AND_PERF_REPORT.md`](dev-docs/A100_DEPLOY_AND_PERF_REPORT.md) | 案例三（2× A100 PCIe 40GB）完整部署与性能报告 |
| [`dev-docs/HARDWARE_TUNING_GUIDE.md`](dev-docs/HARDWARE_TUNING_GUIDE.md) | 硬件特化调优参数全表与换机/换权重重标定手册（线程/自旋/NUMA/显存/拓扑） |
| [`AGENTS.md`](AGENTS.md) | 根级项目约定与方法纪律（按后端分流到 `cuda/AGENTS.md` 与 `musa/AGENTS.md`） |
| [`dev-docs/JOURNAL.md`](dev-docs/JOURNAL.md) | 逐轮实验日志 |
| [`dev-docs/HISTORY.md`](dev-docs/HISTORY.md) | 历史基线、MUSA 5.2 升级过程、已推翻结论 |
| [`dev-docs/MUSA_PERF_PITFALLS.md`](dev-docs/MUSA_PERF_PITFALLS.md) | MUSA / torch_musa / Triton-MUSA 实测问题清单 |
| [`dev-docs/repro/`](dev-docs/repro/) | 可复现实验脚本（含供 MUSA 容器构建归档的 `ar_cpp/*.mu`） |
