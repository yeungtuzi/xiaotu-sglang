# Decode 全路径审计（Qwen3.8-Flash-Next-MXFP4 / MUSA S5000 / TP=2）

> **本文是最终版（2026-11-24），数字全部来自图内 profiler（`QFNMX_GRAPH_PROF` +
> `QFNMX_GRAPH_PROF_CAT`）与零探针 A/B，不是估算。**
>
> * 时间基准：单流 decode 4096 载荷 **57.8 ms/步 = 17.31 tok/s**；
>   关掉 AR（`QFNMX_NO_AR=1`）**34.1 ms/步 = 26.98 tok/s**。
> * 设备时间构成：一次 replay 共 **2834 个 kernel / 33.0 ms**（见 §1），
>   另 ~1 ms 图外串行（采样等）。
> * 权重下限：单卡每步 **4.90 GB**，HBM 1.3 TB/s ⇒ **3.77 ms（265 tok/s）** 是理论天花板。

## 1. 设备时间按类别（权威预算）

| 类别 | 设备时间 | kernel 数 | 均值 | 有效带宽 | 达成率(1.3TB/s) |
|---|---:|---:|---:|---:|---:|
| **厂商 GEMM**（`musa_asm_*ssgemm*`） | **8.53 ms** | 485 | 17.6 µs | 574 GB/s | **44%** |
| **AR**（MCCL） | **6.42 ms** | 147 | 43.7 µs | — | — |
| **elementwise**（`musa::dnn`） | **4.53 ms** | 1090 | 4.2 µs | — | — |
| **MoE 自研**（gu+dn） | **3.89 ms** | 96 | 40.5 µs | 320 GB/s | **25%** |
| misc | 3.72 ms | 464 | 8.0 µs | — | — |
| GDN（Triton 三段） | 1.97 ms | 72 | 27.4 µs | — | — |
| HC（自研 + torch） | 1.87 ms | 289 | 6.5 µs | — | — |
| norm/quant | 1.16 ms | 244 | 4.8 µs | — | — |
| QSA（自研 Triton + topk1） | 0.79 ms | 72 | 11.0 µs | — | — |
| copy | 0.13 ms | 24 | 5.4 µs | — | — |
| **合计** | **33.0 ms** | **2834** | — | — | — |

## 2. 逐段实现方式（CPU / torch / Triton / 自写 ctypes-MUSA / 厂商库）

| # | 阶段 | 代码位置 | 实现 | 设备时间 | 备注 |
|---|---|---|---:|---|---|
| 1 | Embedding | `layers/vocab_parallel_embedding.py` | torch `index_select` | ~0.05 ms | 每步只查 1 行 |
| 2 | RMSNorm / 残差 | `layers/layernorm_sp.py`、`kernels/ops/layernorm/grouped_gemma_rmsnorm.py` | Triton（`_qfnmx_ggn_kernel` 100×6.6 µs） | ~0.7 ms | 已融合 add+rms |
| 3 | **稠密 GEMM**（qkv/o/gate_up/down/lm_head） | `layers/quantization/fp8.py` | **厂商汇编** `musa_asm` | **8.53 ms** | 44% 带宽；自研 Triton GEMV 实测只到 511 GB/s，**打不过** |
| 4 | HyperConnection inject/mix | `layers/hyperconnection.py` | 自写 ctypes（inject 直出 gate）+ Triton 尾 | 1.87 ms | 本轮把 `2*sigmoid` 融进 inject 内核 |
| 5 | GDN 线性注意力（36 层） | `attention/linear/gdn_backend.py` | Triton 三段（conv+recurrent+gating） | 1.97 ms | 三段可再合，估计 −0.5 ms |
| 6 | QSA indexer（12 层） | `qsa/qsa_indexer.py` + `qfnmx_topk.py` | Triton 自研（打分 + `qfnmx_topk_single_row`） | 含在 QSA 0.79 ms | topk 从 218 → 31 µs |
| 7 | QSA 稀疏注意力（12 层） | `qsa/qfnmx_triton.py` | **Triton 自研 split-K flash decoding** | 含在 QSA 0.79 ms | 本轮 −10.3 ms 的主力 |
| 8 | **MoE routed experts** | `qwen2_moe.py::_qfnmx_moe_fast` → `qfnmx_moe.mu` | **自写 ctypes-MUSA（标量 FMA，不走张量核）** | **3.89 ms** | 25% 带宽；厂商张量核路径因被迫 16×32 tile 反而慢 14.7% |
| 9 | MoE router / shared expert | `qwen2_moe.py` | torch + Triton | 含在 GEMM 8.53 内 | shared expert 是 **bf16**（543 MB 全表） |
| 10 | **TP All-Reduce** | MCCL（厂商） | 厂商库 | **6.42 ms 内核 + ~17 ms 等待** | 见 §3 |
| 11 | Sampler / argmax | `srt/sampling/*` | torch | ~0.2 ms | 图外 |

## 3. AR 的定论（本项目最大单项）

| 项 | 数值 | 依据 |
|---|---:|---|
| 每步次数 | 146 = 48 层 × 2 + 2 | 源码结构（attention out_proj、MoE down 各一次 row-parallel） |
| 单次延迟 | **46 µs** | 独立基准 `mccl_lat.py`；**自研 IPC AR 也是 46–56 µs** ⇒ 链路硬下限 |
| 内核时间合计 | 6.42 ms | 图内 profiler |
| 端到端代价 | **24 ms**（57.8 vs 34.1） | `QFNMX_NO_AR` A/B |
| 其中"等对端" | **~17 ms** | 24 − 6.4 − 少量 |
| 可用更快的 MCCL 配置 | **无** | `PROTOS=1` 快 18% 但数值错；其余开关 ±1 µs |

⇒ **AR 不是"库慢"，是"两 rank 每层锁步"的结构性代价**；单次 46 µs 已是硬件往返下限。
摊薄手段只有"每步多 token"：MTP 5 token/步 → **23.4~28.0 tok/s**；并发 8 → **66.3 tok/s**。

## 4. 收益排序（按实测空间，已扣掉"打不过厂商"的项）

| 优先级 | 动作 | 当前 | 预计可省 | 风险 |
|---|---|---:|---:|---|
| P0 | 减少/隐藏 AR 锁步（需厂家或自研替换 MCCL 的**同步方式**，不是延迟） | 24 ms | ≤17 ms | 高（需改 sglang 通信层） |
| P1 | 稠密 GEMM 换大 tile 张量核（TileLang） | 8.53 ms | ≤3.6 ms | 中（自研 Triton 已证打不过，需 TileLang 级调优） |
| P2 | MoE 张量核版（TileLang，kernel 内 MXFP4 解包） | 3.89 ms | ≤2 ms | 中（TileLang 位运算 layout 受限，进行中） |
| P3 | GDN 三段合一 | 1.97 ms | ~0.5 ms | 低 |
| P4 | elementwise 融合 | 4.53 ms | 不明（J101 实测被重叠吃掉） | 低 |
| — | shared expert / HC 权重 FP8 化 | bf16 543 + 52 MB | ~0.3 ms | 低 |
| — | lm_head FP8 化 | 已实现（`QFNMX_LM_HEAD_FP8`） | ~0.05 ms（噪声内） | 已验收 |

## 5. 已达成（本会话）

| 指标 | 会话初 | 现在 | 变化 |
|---|---:|---:|---:|
| decode（4096 载荷，单流） | 12.5 | **17.31** | **+38.5%** |
| decode（`NO_AR`，AR 为零的上限） | — | 26.98 | — |
| decode（MTP 5 token/步） | 22.5 | **23.40 / 28.00**（4096/8192） | +4~24% |
| decode（并发 8 聚合） | — | **66.30** | — |
| prefill（4096） | 1732 | **3644** | +110% |
