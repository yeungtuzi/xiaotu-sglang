# 更新日志

遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 与语义化版本。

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

[0.2.0]: https://github.com/yeungtuzi/xiaotu-sglang/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/yeungtuzi/xiaotu-sglang/releases/tag/v0.1.0
