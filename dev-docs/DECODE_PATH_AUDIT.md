# Decode 全路径静态审计（Qwen3.8-Flash-Next-MXFP4 / MUSA S5000 / TP=2）

> 目的：把 decode 一步（bs=1，context 4096）从入口到采样，**逐段标出实现方式**
> （CPU / torch / Triton / 自写 ctypes-MUSA / TileLang / 厂商库），
> 并给出 FP8 + 自研算子化的收益排序。
>
> 时间基准：2026-11-23，QSA split-K 落地后 **62.0 ms/步（16.12 tok/s）**。
> 成本列标注来源：`实测` = 零探针 A/B（关掉该段看端到端差）；`反推` = 由 A/B 差反解；
> `微基准` = 单独 kernel 计时。

## 1. 逐段实现表

| # | 阶段 | 代码位置 | 当前实现 | 成本 (ms/步) | 占比 | 依据 | FP8 空间 | 自研算子空间 |
|---|---|---|---:|---:|---|---|---|---|
| 1 | Embedding | `layers/vocab_parallel_embedding.py` | **torch** `index_select`（GPU） | ~0.05 | 0.1% | 反推 | — | 无 |
| 2 | RMSNorm / PLE 残差 | `layers/layernorm_sp.py` | **Triton**（fused add+rms） | ~1.5 | 2.4% | 反推 | 输出可直接 FP8 量化（省一次往返） | 中 |
| 3 | 稠密 GEMM：qkv / o / gate_up / down / lm_head | `layers/quantization/fp8.py` → `w8a8_block_fp8_matmul_triton` / `triton_scaled_mm` | **Triton**（FP8 权重已就位） | ~8–10 | 13–16% | 反推（"other glue" 主体） | **已 FP8** | **高**：M=1 是纯带宽题，Triton 版未打满带宽 |
| 4 | HyperConnection inject + mix（48 层） | `layers/hyperconnection.py`（`_qfnmx_hc_inject` / `_qfnmx_hc_mix_tail_impl`） | **torch einsum + Triton 尾** | **5.6** | 9.0% | 实测（J64 系列） | 高（K=10240 的混矩阵） | **高**：厂商 `fused_hc_mix` 在 MUSA 更慢（原子/栅栏），需自写 |
| 5 | GDN 线性注意力（36 层） | `layers/attention/linear/gdn_backend.py` → `causal_conv1d_triton` + `TritonGDNKernel.decode` + `fused_gdn_gating` | **Triton**（三段） | **4.9** | 7.9% | 实测 | 中（state 可存 FP8） | 高：三段可合一（conv+gate+recurrent） |
| 6 | QSA indexer（12 层） | `qsa/qsa_indexer.py` → `qsa_mqa_decode` + `fast_topk` + `expand_qsa_block_indices` | **Triton**（3 个 kernel/层） | **4.0** | 6.5% | 实测（`QFNMX_SKIP_INDEXER`） | 中（打分可 FP8） | 高：打分+topk 融合成 1 个 kernel |
| 7 | QSA 稀疏注意力（12 层） | `qsa/qfnmx_triton.py::qsa_packed_decode_triton` | **Triton 自研**（split-K flash decoding） | **7.3** | 11.8% | 实测（本 session −10.3 ms） | 中（KV 已是 bf16/FP4） | 中：再融合 gather 可省一次写读 |
| 8 | MoE routed experts（48 层） | `models/qwen2_moe.py::_qfnmx_moe_fast` → `qfnmx_moe.mu`（`moe_gu_kernel` + `moe_dn_kernel`） | **自写 ctypes-MUSA** | **3.4** | 5.5% | 实测（34.7 µs/层 in-graph） | **已 FP4 权重** | **高**：实测 182 GB/s vs 峰值 1300 GB/s（14%） |
| 9 | MoE router + shared expert + 累加 | `qwen2_moe.py` / `models/qwen4_exp.py` | **torch + Triton** 混合 | **9.0** | 14.5% | 实测（skip 探针差值） | 高 | **极高**：一个小 MR=1 的 GEMM 链占了 14.5% |
| 10 | TP All-Reduce（96 次/步） | MCCL（厂商） | **厂商库** | **13.9** | 22.4% | 实测（`QFNMX_NO_AR`） | **高**：FP8/bf16→fp8 可减半流量 | 中：字节数是硬成本，PCIe 级带宽 ~30 GB/s |
| 11 | Sampler / argmax | `srt/sampling/*` | **torch**（GPU） | ~0.2 | 0.3% | 反推 | — | 无 |
| 12 | MTP 额外层（交互档） | 同 2–9，1 层 | 同上 | ~1.3/层 | — | 实测 | 同上 | 同上 |

合计 ≈ 62 ms/步（与实测一致）。**注**：第 3/9 项的拆分来自"other glue ~14 ms"与
`QFNMX_SKIP_MOE` / `QFNMX_SKIP_SHARED` / `QFNMX_SKIP_GATE` 三组探针的差值，属反推，下一轮用零探针再钉一次。

## 2. 与理论上限的差距

- 权重总量 ~54 GB/rank，decode 每步读 **4.90 GB/rank**；HBM 1.3 TB/s ⇒ **3.77 ms/步硬下限**（265 tok/s）。
- 现状 62.0 ms/步 ⇒ 达成率 **6.1%**。
- 逐段看，差距最大的两处：
  1. **MoE 自研 kernel 只有 182 GB/s**（14% 带宽）—— 同一条链上最该 TileLang 化的地方；
  2. **router+shared expert 9.0 ms**（14.5%）—— M=1 的小 GEMM 链，几乎全是延迟/往返。
- **AR 13.9 ms（22.4%）是 PCIe 级带宽的硬成本**：这部分的唯一出路是**减少字节数**
  （FP8 通信 / 与 GEMM 融合做 split-K reduce），而不是换 kernel。

## 3. 收益排序（按"每步可省 ms × 实现难度"）

| 优先 | 动作 | 目标段 | 预期省 | 理由 |
|---|---|---|---:|---|
| **P0** | router + shared expert + 残差累加 **融合成 1 个 TileLang kernel**（FP8 权重直读） | #9 | **−6 ~ −7 ms** | 9.0 ms 里绝大部分是 4–6 次小 kernel 往返；M=1 纯带宽 |
| **P0** | MoE routed kernel **TileLang 重写**（目标 ≥800 GB/s） | #8 | **−2.5 ms** | 实测 182 GB/s，14% 带宽；同形状 A100 级实现可到 60–70% |
| **P1** | **AR 改 FP8** + 与 o_proj/down_proj 的 epilogue 融合 | #10 | **−5 ~ −7 ms** | 13.9 ms 中约一半是字节数；FP8 直接减半 |
| **P1** | QSA indexer：打分 + topk + expand **三合一** | #6 | **−2.5 ms** | 每层 3 个 kernel，2048 行打分后立即选点，无需落回 HBM |
| **P2** | GDN：conv + gate + recurrent **三合一** | #5 | **−2 ms** | 36 层 × 3 kernel 的往返 |
| **P2** | HC：inject + mix **单 kernel、FP8 输出** | #4 | **−3 ms** | 现在 torch einsum + Triton 尾两段 |
| **P3** | 稠密 GEMM 换 TileLang split-K GEMV（打满带宽） | #3 | **−3 ~ −4 ms** | M=1 下应接近 4.90 GB/步 ÷ 1.3 TB/s |
| **P3** | RMSNorm 输出直接 FP8（省一次量化往返） | #2 | **−0.5 ms** | 与 #3 联动 |

**合计潜在 −24 ~ −28 ms/步**：62.0 → **34–38 ms/步（26–29 tok/s）**；
再叠加 MTP（交互档 4 步，实测 ×1.7）⇒ **45–50 tok/s**。
若要再上一个数量级，必须解决 **AR 的 PCIe 带宽**（13.9 ms → 若能压到 3 ms）
与 **权重带宽达成率**（MoE 段 14% → 70%）。

## 4. 执行纪律

1. 每步：本地改 → git 快照 + tag → `tools/deploy.py` → 正确性（ruler + 长输出语义闸门）→ 速度 → 写 JOURNAL。
2. 同路径改动要求**逐字一致**；batch-shape/并行度类改动按 `KERNEL_AB_TILELANG.md` §8 分级验收。
3. 微基准**不能**单独作为结论（J73 法则：只有替换掉厂商主导 kernel 才有端到端收益）。
4. 每次都用**零探针 A/B** 复核成本归因，不信任 profiler 的时序（会高估 ~3.5×）。
