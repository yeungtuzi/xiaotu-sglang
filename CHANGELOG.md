# 更新日志

遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 与语义化版本。

## [Unreleased]

覆盖 `v0.3.0` 之后的里程碑（`2026-12-06 — 2026-12-25`）。

### 新增（Added）

- **A100 统一 `TieredSparseKV` 分层稀疏 KV 卸载**（`dc3de5b`..`eee69f4`，v1.7 实盘验证）：
  - `DS41F-1214` **`4×1M`**（`4,194,304` tokens，GPU Hot `128K`，Host Pinned `6.25 GiB/rank` 初始化 `0.47s / 0.39s`，VRAM 余量 `3,335 MiB`，完整保留 `46.2 slots/layer` + Tile-Ring + 18 个 CUDA Graph，2K/7K/14K/21K 4/4 Needle 全中）。
  - `Qwen4-35B-A3B-NVFP4` **`8×1M`**（`8,388,608` tokens，并发上限 `4 → 8`，Mamba 槽位 `20 → 40`，`fp8_e4m3 + gs32 FP16 scale` QSA Indexer 仅占 `2.92 GiB` 较 BF16 `-46.9%` 且 `logit_cos=0.999872` / `top64_in_512=100%`，Host Pinned `88.00 GiB` 初始化 `7.06s`，VRAM 余量 `1,554 MiB`，`19.8K` Needle 命中）。
  - 新增模块：`cuda/a100/{tiered_sparse_kv.py,sm80_tiered_kv_kernels.cu,cpu_tiered_kv_gather.cpp,test_tiered_sparse_kv_unit.py}`，补丁器覆盖 `119/119 [skip]`，设计与实盘记录见 [`dev-docs/A100_TIERED_SPARSE_KV_DESIGN_AND_PLAN.md`](dev-docs/A100_TIERED_SPARSE_KV_DESIGN_AND_PLAN.md)。
- **A100 `DS41F-1214` Phase 1–4 混合推理与严格无损（`TVD=0`）加速**（`b14fca0`、`8e04c03`、`7d71fd2`、`15dad55`）：
  - Phase 1–3：W-TinyLFU 热专家池、纯 GPU DSpark Context Recall、CPU AVX-512 SwiGLU、`SPIN_IDLE_US=2000`、XTUP v2 注水分配与硬件调优指南 [`dev-docs/HARDWARE_TUNING_GUIDE.md`](dev-docs/HARDWARE_TUNING_GUIDE.md)（`c1_prose_t06`: `16.80 → 36.13 tok/s` `+115.1%`，`c4_t06`: `58.81 → 88.48 agg tok/s` 峰值 `93.57`，`c1_code_greedy` 热态 `63.60 tok/s`，`18K` prefill `2,142.7 tok/s`）。
  - Phase 4（移植 `xtier v0.2.2–v0.2.5` 严格无损加速）：`dspark_superblock.py`（TP=2 `cpu_group` 广播）、`dspark_draft_lmhead.py`（SM80 NVFP4 4/6-MSE 私有 draft head）、BF16 回读 `stochastic_sam_mix`、Dinkelbach 更新截断、多模态 62-bit `pad_value` 哨兵清理，分析报告见 [`dev-docs/XTIER_V025_DS_SPEEDUP_ANALYSIS.md`](dev-docs/XTIER_V025_DS_SPEEDUP_ANALYSIS.md)。
- **A100 可复现 CUDA 运行时 Docker 镜像与零 GPU 验证套件**（`b96b565`）：`cuda/a100/docker/{Dockerfile,entrypoint.sh,build_a100_image.sh,verify_ds41f_cpu_only.py}`，支持 `ds41f` / `qwen4` 双入口与 k3s/GPUStack 调度，零 GPU 下实测 `DS41F-1214` 真实权重 `MOE_MXFP4` 对拍 `cos=0.999998/0.999999`。
- **A100 Qwen4 FP8 `4×256K`（`1M`）与 RTX PRO 6000（`sm_120`）整层混合卸载**（`626d239`、`9e36892`、`1fa5117`）：A100 SM80 FP8 KV QSA（`162–223 tok/s` 单路，`559 tok/s` bs=4）；SM120 `Qwen3.8-Flash-Next-NVFP4` 整层混合 MoE 与 Colab 工具链（`cuda/sm120/`，见 [`cuda/sm120/COLAB_RTX6000_GUIDE.md`](cuda/sm120/COLAB_RTX6000_GUIDE.md)）。
- **MTT S5000 Qwen4-NVFP4 GPU4 优化、FP8 `[128,128]` Triton 调优与 Route A Phase 0–4**（`4d90b2c`、`980dbcf`、`5a1fac0`）：原生 `fp8_e4m3`/`fp8_e5m2` Triton Tensor-Core QSA + 自适应 NEXTN MTP（单路 `41.6 → 63.2 tok/s` `+51.2%`，bs=4 `+77.6%`，prefill `+75.9%` `3,698.1 tok/s`，KV 池 `3.62M–4.12M`，报告 [`dev-docs/QWEN4_NVFP4_S5000_OPT_REPORT_2026-12-06.md`](dev-docs/QWEN4_NVFP4_S5000_OPT_REPORT_2026-12-06.md)）；10 套 S5000 `[128,128]` FP8 调优 JSON + M-aware 回退（[`dev-docs/MUSA_S5000_FP8_TRITON_TUNING_2026-12-10.md`](dev-docs/MUSA_S5000_FP8_TRITON_TUNING_2026-12-10.md)）；Route A 前缀粘性路由 `common/deploy/sticky_router.py`、`musa/tools/numa_mem_guard.py`、M1000 NVFP4 4K NVMe 专家分页默认启用。
- **跨后端共享补丁、默认项与开源协议**（`ea02938`、`f0a7341`、`8fcf81e`、`59ec7ae`、`2c56cfd`、`b14fca0`、`6595909`）：GPU 无关 `DS41F-1214` 防注入编码、Qwen4 thinking 参数清理、DS41F v2 & Qwen4 rank-2 输出侧编辑；默认开启 `enable_cache_report=True` 与 `weight_loader_drop_cache_after_load=True`；新增 [`LICENSE`](LICENSE)（`MITNC-1.0`）。

### 变更（Changed）

- **方案 B 单仓解耦 Monorepo 重构**（`a557539`、`3b8be6f`）：仓库按硬件后端拆分为 `cuda/`、`musa/`、`common/`；新增 `cuda/pyproject.toml`、`cuda/xiaotu_sglang_cuda/` 及各后端独立 `README.md` / `AGENTS.md`。
- MUSA `qfnmx_cpu_moe.py` 环境变量瘦身（`98b56cc`，仅保留 5 个部署开关，自动激活 CPU 引擎）；移除 `looped-mtp-exp` 工作树中的 50k draft 权重（`e2f70a4`）；将 response-signing 移出引擎仓至独立 `trusted-llm-service`（`1209f9e`）。

### 修复与安全（Fixed & Security）

- **API 网关安全加固**（`c75495e`）：移除 `OPEN_PATHS` 未鉴权透传、拦截原始与解码路径穿越、catch-all 代理收敛至 OpenAI 推理白名单、校验上游地址、Master Key 常量时间比对（[`tests/test_gateway_security.py`](tests/test_gateway_security.py) 15/15 离线通过）。
- **MUSA 内存与稳定性修复**（`5049786`、`41b3267`、`7e57235`、`4d90b2c`）：MoE 权重原地 pin 替换消除 **270 GiB** 重复 Host RAM；fallback MLA 累加器零初始化 + 默认 `head_block=4` + 热池 swap 活跃槽位保护；修复 `TritonAttnBackend` `bs == max_bs` 时 `cuda_graph_custom_mask` 越界；根治 S5000 `NEXTN` varlen padding `TARGET_VERIFY` 非法访存（`err 700`）。
- **A100 `TieredSparseKV` 上线期根因修复**（`2818b77`、`7404ace`、`53f306c`、`4f064e6`）：3D/topk mask 与 QSA partial-block hydrate/decode 写路径图安全化；避开 `MADV_HUGEPAGE` compaction 停顿（`88 GiB` 初始化降至 `7.06s`）并强制 `MPOL_PREFERRED` NUMA + 严格 `cudaHostRegister`；兼容 `KVLayout.V4` 576B 填充页与定长页 prefill 打包；完整映射 DS41F 全部 38 层消费层、prefill 跳过 decode swap、保护 `loc<=0` 哑槽位。

## [0.3.0] - 2026-12-06

### 新增（Added）

- **NVIDIA A100 SM80 单卡 Qwen4-35B-A3B-NVFP4 快速 Decode**（`86dbb70`、`efa02f5`）：NEXTN MTP + SM80 Marlin W4A16 + 直连 QSA，BF16 `256K` 下单路 `179–241 tok/s`、`bs=8` `981 tok/s`（报告见 [`cuda/a100/SM80_QWEN4_OPTIMIZATION_REPORT.md`](cuda/a100/SM80_QWEN4_OPTIMIZATION_REPORT.md)）。
- **Jetson AGX Thor（`sm_110`）Qwen4-35B-A3B-NVFP4 栈**（`cd894f2`、`967a680`、`81c48ce`）：FP8 dense/head + NVFP4 draft head + FlashInfer GDN + Qwen4 SDPA 视觉塔与 OpenAI/Anthropic thinking 参数（prefill `~3,700 tok/s`，单路 decode `70–100 tok/s`，报告见 [`cuda/thor/SM110_OPTIMIZATION_REPORT.md`](cuda/thor/SM110_OPTIMIZATION_REPORT.md)）。
- **全平台默认空闲休眠**（`287bbfa`）：默认 `sleep_on_idle=True`（提供 `--no-sleep-on-idle` 退出开关）。

### 修复（Fixed）

- **Thor SM110 Speculative Sampling JIT**（`890e243`）：兼容 `flashinfer 0.6.17` 7 参数 `DeviceSamplingFromProb`。

## [0.2.0] - 2026-12-05

首个跨平台多模型基线版本：在统一 SGLang 分支上覆盖 **MUSA（MTT S5000 `MP31` / MTT M1000 `MP22`）与 CUDA（2× NVIDIA A100 PCIe 40GB `SM80`）** 双后端、GPU 全驻留与 GPU+CPU 分层混合两类推理形态，以及 `Qwen3.8-Flash-Next-MXFP4`、`DeepSeek-V4.1-Flash-1017`、`Qwen4-35B-A3B-NVFP4` 三款模型。

### 新增（Added）

- **案例一（MTT S5000 全驻留 `qfn-mxfp4`，TP=2 / TP=4）**：
  - 三档 256B 对齐 1-shot Wide LSA All-Reduce（`libqfnmx_lsa_ar.so`，`<= 240 KB` 覆盖 `bs<=48`，4 卡 Graph-98 延迟 `12.18–37.18 µs/AR`，较 MCCL 2.30.4 快 `1.21×–3.63×`）。
  - 三档 BS 自适应 MTP（`tools/qfn_tp2_adaptive_mtp.json`：`bs<16→3`、`16≤bs<48→1`、`bs≥48→0`）。
  - Multi-row QSA Split-K、GDN `warps=8`、FP8/BF16 GEMV 与 HC Fused 算子，以及 TP=4 全套启动脚本与正确性/并发验证。
- **案例二（MTT S5000 单卡分层 `ds41f`，TP=1，PR #1）**：
  - 零分配 MUSA Graph Arena（`patches/musa_graph_arena.py`、`patches/musa_graph_alloc/`）。
  - 两遍零溢出稀疏 MLA；自研 MP31 FP8 Prefill（MUTLASS，单算子峰值 `wq_b 603.3 TFLOPS`）与原生 `M=1..8` FP8 Decode GEMV。
  - 原生 4-bit MXFP4 GPU MoE 内核（`17.95 MiB/专家`，`537 GB/s`）与 1,280 槽 Hot-Pool v3。
  - 严格 NUMA 本地化 CPU MoE（`avx512_bf16_vbmi_mr4nr4_numa`）、3 层 GPU 常驻 DSPARK 草稿（`6.78 GB`）及 `XTS_PIN_WEIGHTS_GB=300` 消除 40 层 pinned LRU 颠簸。
- **案例三（2× NVIDIA A100 PCIe 40GB CUDA `ds41f`，TP=2，PR #2）**：
  - `a100/` 独立 SM80 优化栈（40 项幂等 SGLang 补丁）、原生 SM80 BF16 宽度 4-bit MXFP4 Large-M/Small-M TC 内核与 `0.840 GiB/rank` 零暂存 Row-Major Tile-Ring。
  - Zen4 AVX512-VNNI `xiaotu-moe`、半静态 CPU+GPU Co-Prefill、36 槽/层热专家池、`O_DIRECT` Engram 极速加载（目标权重加载 `1,706.55 s → 343–451 s`）及三档 BS 自适应动态 DSPARK（`k=6→4→1 bypass`）。
- **新平台与模型支持（MTT M1000 `MP22` & `Qwen4-35B-A3B-NVFP4`，PR #3 / PR #4）**：
  - 支持 MTT M1000（aarch64 30.06 GiB 统一内存）及 MUSA `MP31`/`MP22` 运行时自动检测。
  - 在 CUDA（A100 GPU0）、MTT M1000 与 MTT S5000（GPU4）全线适配官方未修改版 `Qwen4-35B-A3B-NVFP4`（含原生 `libmusa_nvfp4_moe.so`、128 分片 PLE 零拷贝加载、VL/reasoning/tool-call 解析器及 A100 GPU0 测速脚本 `a100/bench_qwen4_gpu0.py`）。
- **文档与报告**：新增 [`INSTALL.md`](INSTALL.md)、MCCL 2.30.4 vs LSA 原厂技术报告（`dev-docs/MCCL_LSA_ALLREDUCE_VENDOR_REPORT_2026-12-03.md`）、A100/M1000/S5000 Qwen4 专项报告及 27 页离线单文件 HTML 技术报告（`dev-docs/report-2026-12/`）。

### 修复（Fixed）

- Triton FP8 `num_stages=1` 修复 MUSA 页边界非法访存（Layer 2 IMA）；MUSA Overlap Scheduler 补齐 WAR 栅栏。
- 将 `bs=256` 纳入 `--cuda-graph-bs-decode` 图捕获，消除高并发回落。
- 修复 TP=4 非 4 倍数长度 LSA 相邻 CTA cacheline 竞态与 `bs=32` 图挂死（`QFNMX_QSA_EXTEND_GRAPH=0`）。
- 根治 `ds41f` 8 处静默正确性/IMA 缺陷与 `bs=3` verify 填充断言。
- A100 GPU0 `a100/launch_a100_gpu0_aux.sh` 补齐 `--chat-template`、`--mm-attention-backend sdpa` 与 `--max-mamba-cache-size 128`。

### 性能摘要（各案例同环境实测）

| 案例 / 模型 / 平台 | 关键指标（实测） |
|---|---|
| 案例一 `qfn-mxfp4`（S5000 TP=2） | `4K+128` Decode `52.80 tok/s`；纯解码 `bs=256` `988.0 tok/s`；`16K` Prefill `3,997.8 tok/s` |
| 案例一 `qfn-mxfp4`（S5000 TP=4） | `4K+128` Decode `62.95 tok/s`、`16K+16` `67.93 tok/s`；纯解码 `bs=256` `1,253.3 tok/s`；`16K` Prefill `5,838.3 tok/s` |
| 案例二 `ds41f`（S5000 TP=1） | `T=8192` 冷 Prefill `1,839.7 tok/s`（`4.453 s`）；Milestone D Decode `BS=1 21.76 tok/s`、`BS=4 40.43 tok/s`；KV `4.66M` tokens |
| 案例三 `ds41f`（2× A100 40GB TP=2） | 冷 Prefill `8K 2,520.73 tok/s`、`16K 2,515.17 tok/s`；Decode `BS=1 44.98–50.16 tok/s`（`56.59 ms/step`）、`BS=4 100.86 tok/s`、`BS=8 129.32 tok/s`；KV `2.51M` tokens |
| `Qwen4-35B-A3B-NVFP4`（S5000 GPU4） | Decode `bs=1 41.6–42.0 tok/s`、`bs=8 95.7 tok/s`；Prefill `~2.1k tok/s` |

## [0.1.0] - 2026-11-24

首个可用版本：在 2×MTT S5000（MUSA）上用 SGLang 跑通 **Qwen3.8-Flash-Next-MXFP4**
（TP=2，权重全驻留 GPU），并在 **MUSA 5.2.0 + MCCL 2.4.0** 干净栈上完成正确性与性能验证。

### 新增（Added）

- **MXFP4 数据格式支持**（专家权重 `W4A8_MXFP4_FP8`，group 32）：反量化路径、量化方法注册、
  权重加载与形状校验全部本地实现；MXFP4→FP8 的 LUT 位操作展开实测 **0 误差**（6,553,600 元素）。
- **Qwen3.8-Next-Flash 模型移植**：48 层（36 层 GDN 线性注意力 + 12 层 QSA 稀疏注意力）、
  MoE E=512/topk=10、24 q head / 2 kv head、head_dim 256、vocab 248,320、1 层 MTP。
- **QSA 自研内核**：split-K 解码注意力 + 单行 top-k（`qfnmx_topk_single_row` 31 µs，
  替代厂商 `fast_topk` 218 µs）+ packed decode；合计 **−10.3 ms/步**。
- **全图 decode 捕获**（`--cuda-graph-backend-decode full`），含自研 ctypes kernel 的图内可捕获修复。
- **PLE（pinned-memory expert offload）** 路径与 n-gram/SC 前缀匹配。
- **工具链**：ruler 正确性探针（C1/C2/C3）、语义闸门（`tools/semgate.py`）、
  并发解码扫描（`tools/bench_bs.py`，边际法剥离 prefill）、MCCL/AR 延迟-带宽标定
  （`dev-docs/repro/mccl_bench_thr.c`）。

### 变更（Changed）

- **整体升级到 MUSA 5.2.0 + MCCL 2.4.0**，并以独立镜像 `xiaotu/sglang-musa52:v1` 与旧栈**完全隔离**：
  torch **2.11.0.post2+musa5.2.0**（厂商 wheel）、torch_musa 2.11.0.post2、muDNN 3.4.0、
  Triton-MUSA 3.6.0、sglang-kernel **0.4.2.post2（源码编译）**、TileLang-MUSA 0.1.8。
- MCCL 的 **5 KB all-reduce 固定延迟 42.0 → 24.9 µs（−41%）**，渐近带宽四代恒定 31 GB/s
  （`t = a + bytes/B` 拟合：a 41.8 → 24.7 µs）。
- 依赖硬约束：`transformers==5.6.0`、`numpy==1.26.4`（写进镜像，勿随手升级）。

### 修复（Fixed）

- **并发 bs≥3 崩溃**（`repeats can not be negative` / `_assert_async` 边界失败 / 挂死）：
  根因是「5.x 运行时 + 4.3.5 编的厂家 `.so`」的 ABI 混用造成内存破坏，全 5.2 原生编译后消失。
- **"16K prefill 必须 `--chunked-prefill-size 8192`"** 的旧结论作废：`32768` 下 16K 稳定 3,732 tok/s。
- QSA 空批次崩溃、容量断言改 readback、`configs/qwen3_asr.py` 的 AutoConfig 注册加保护。

### 性能（TP=2，GPU1/2）

| 指标 | 4.3.5 基线 | 0.1.0（5.2 干净栈） |
|---|---:|---:|
| 单流 decode | 17.89 tok/s | **18.5 tok/s** |
| MTP 单流 | 23.40 tok/s | **31.0 tok/s**（+33%） |
| 纯 decode 并发 128 | 511.9 tok/s | **567.8 tok/s**（+11%） |
| 纯 decode 并发 192（峰值） | 651.6 tok/s | **695.6 tok/s**（+6.8%） |
| 纯 decode 并发 256 | 535.4 tok/s | **578.7 tok/s**（+8%） |
| prefill 1K / 4K / 16K | — | **2,145 / 3,328 / 3,732 tok/s** |

正确性：ruler **C1 = 0.0**（非 MTP 与 MTP 均通过）+ 语义闸门通过。
（C2/C3 对稀疏注意力模型不适用，见 `dev-docs/JOURNAL.md` J143。）

### 已知问题（Known issues）

见 `README.md` 的「遗留问题」8 项，主要包括：厂商 pip 源 403（拿不到官方 sglang-kernel/MATE/TileLang wheel）、
`mate`/`compressed_tensors`/FA3/`deep_gemm` 缺失（已改为"缺失即跳过"）、MTLink 未被使用（带宽仍 31 GB/s）、
kernel 内 AR（LSA/Window）未验证、MTP 在 bs≥16 退化。

### 复现

```bash
# 1) 镜像与容器
docker start sgl52run        # 镜像 xiaotu/sglang-musa52:v1（TP=2，GPU1/2）
# 2) 启动（非 MTP）
docker exec sgl52run bash -c "LOG=/h/probe/x.log bash /h/run52.sh"
# 3) 正确性 + 基准
docker exec sgl52run bash -c "cd /h && python3.10 ruler.py --ids /h/transfer/ids_src.json --len 512 1024"
docker exec sgl52run bash -c "cd /h && python3.10 bench_bs.py 31004 /h/transfer/ids_src.json --bs 1 4 8 16 32 64 128 192 256"
```

构建细节见 `README.md`「MUSA 5.2.0 + MCCL 2.4.0 升级」；逐轮实验记录见 `dev-docs/JOURNAL.md`（J1–J152）。

[Unreleased]: https://github.com/yeungtuzi/xiaotu-sglang/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/yeungtuzi/xiaotu-sglang/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/yeungtuzi/xiaotu-sglang/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/yeungtuzi/xiaotu-sglang/releases/tag/v0.1.0
