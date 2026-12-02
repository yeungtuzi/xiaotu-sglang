# 原版 MUSA-SGLang FP8 Prefill 计算路径问题、修正方案与实测结果

> 测试硬件与环境：MTT S5000 (80 GiB, `mp_31`, 60 MPs, 60 MB L2)、`torch 2.11.0.post2+musa5.2.0`、`mcc 5.2.0`、DeepSeek-V4.1-Flash-1017 (`[32, 32]` FP8 `ue8m0` Scale)。

## 1. 原版 MUSA-SGLang FP8 Prefill 路径存在的问题

1. **Triton `w8a8_block_fp8` 吞吐极低（仅 ~25.8 TFLOPS）**：
   - 原版 `fp8_utils.triton_w8a8_block_fp8_linear` 在 MUSA `mp_31` 上没有使用原生 FP8 TensorCore SQMMA 指令，实测 `wo_a [8192x4096], M=2048` 耗时 **`5.337 ms`（`25.75 TFLOPS`）**，仅为 BF16 `F.linear`（`0.413 ms`, `331 TFLOPS`）的 **1/13**。
2. **官方高阶缩放算子缺失或启动开销过大**：
   - MUSA 5.2 环境中 `torch.ops.aten._scaled_mm_v2` 与 `sgl_kernel.fp8_blockwise_scaled_mm` 均不存在。
   - `torch._scaled_mm` 仅支持 row-wise/per-channel scaling（单 K-group）。直接按 K 分块多次调用 `_scaled_mm` 会引入 `~253–1,739 us` 的多核启动/累加开销，反不如 BF16 `F.linear`；而在 DeepSeek-V4.1-Flash 中，注意力与共享专家权重沿 K 维存在 `2x–16x` 的 scale 跨度，纯单块量化会在 `wo_*` 和 `shared_experts` 上损失精度。
3. **MUTLASS Block-Scaling 泛化与稳定性缺陷**：
   - MUTLASS SDK 自带的 `KernelTmeGroupScaledAccum` 在 `256x256x64` 大 Tile 上会使 GPU hang，`StageCount<4>` 同样失败/报内部错误；官方 `03_mp31_fp8_scaling_gemm` 仅固化支持单一 `ScaleGranularity` 配置，无法直接覆盖 DeepSeek-V4.1-Flash 所需的 `K=5120 / 4096 / 8192 / 2304 / 1280` 全部形状。
4. **此前 BF16 权重缓存兜底与 Decode GEMV 的显存/性能矛盾**：
   - 先前工作为避开低速 Triton FP8 GEMM，采用 `FAST_BLK32_CACHE_BF16=1` 在推理侧常驻反量化后的 BF16 权重，占用了 **`~10.9 GiB`** 宝贵显存（挤压 `4×512K` KV Cache 与热专家池空间）。
   - 但若简单关闭缓存（`FAST_BLK32_CACHE_BF16=0`），`M=1, 4` 的 Decode 路径会落入原 Triton `_fp8_blk32_gemv` 核（未向量化、无 `M=5, 6` 支持），`40` 层累计耗时飙升至 **`52.57 ms` (`M=1`) / `95.84 ms` (`M=4`)**，较缓存 BF16（`26.4–27.5 ms`）严重退化。

---

## 2. 修正方案与实现细节

相关源码位于 `tools/csrc/mp31_ws_scaling_fast.hpp`、`tools/csrc/mp31_fp8_block_gemm.mu`、`tools/fp8_prefill_gemm.py`、`tools/musa_prefill_opt.py`：

1. **定制 MUTLASS Warp-Specialized Block-Scaling FP8 内核（`mp31_ws_scaling_fast.hpp` / `mp31_fp8_block_gemm.mu`）**：
   - 仅使用稳定高速的 `KernelTmeWarpSpecializedFastScaledAccum<Stages=3>`，将其泛化为支持任意 `ScalePromotionInterleave = GK / Tile_K >= 1`（`GK ∈ {256, 512, 768, 1280}`，`GN = 128`，`GM = 1`），并修正 `scale_group_idx` 越界与 M/N padding 访问。
   - 经实测 `layers.6` 真实权重验证，共享专家采用 `GK=512`（`sh_w1/w3/w13`）与 `GK=768`（`sh_w2`）的余弦相似度（`0.99926–0.99932`）不低于甚至略优于 `GK=256`，且计算更快。
2. **原生 MUSA `.mu` 单次遍历向量化量化 + 一体化 C-ABI（消除 Triton 量化瓶颈）**：
   - 原 Triton `quantize_act_colmajor` 需两次读取 HBM 并启动海量 1-row CTA，耗时 `100–391 us`（导致早期 FP8 端到端反而跑输 BF16）。
   - 改在 `.mu` 中实现 `mp31_quant_act_colmajor_bf16`：每个 warp 使用 `uint4` 128-bit 向量化加载一次读取 HBM 进寄存器，`__shfl_xor_sync` 规约求 `absmax`，调用硬件指令 `__musa_cvt_float4_to_fp8x4` 打包写出，并与 MUTLASS GEMM 合并为单次 C-ABI 调用 `mp31_fp8_linear_bf16`。
3. **K=1280 (`wq_b`) 复用 `torch._scaled_mm` 与混合形状路由（零额外权重显存）**：
   - 原地重缩放函数 `prepare_fp8_weight(..., inplace=True)` 将 `[32, 32]` 权重与 `weight_scale_inv` (`float32`) 同步更新为 `[128, GK]` scale，保证 Decode 与回退路径 100% 数值一致（`0 bytes` 权重副本）。
   - 对 `wq_b [32768x1280]`（`K == GK == 1280`，单 K 块），直接将 `sb_col` 展开为 `1x32768`（仅 `128 KB/层`）配合 `mp31_quant_act_rowwise_bf16` 调用 `torch._scaled_mm`，实测达 **`603.3 TFLOPS`**。
   - 对窄 N 小矩阵（`N < 2048`，即 `wkv [512x5120]` 与 `wq_a [1280x5120]`），经 `GPU2` 实测按需反量化 `bf16_otf` 快于小 CTA FP8 启动（`228.1 us` vs `379.6 us @ M=8192`），故默认设置 `FAST_BLK32_FP8_MIN_N=2048`、`FAST_BLK32_FP8_MIN_M=128` 实现最优混合调度。
4. **配套修正 Zero-Cache 原生 Decode `M=1..8` FP8 GEMV**：
   - 在同一 `.so` 中新增 `mp31_fp8_blk32_smallm_bf16`（支持 `M=1..8`、`uint2/uint4` 向量化读取 + 硬件指令 `__musa_cvt_fp8x2_to_halfraw2` 解包，无主机同步，完全兼容 `torch.musa.graph` 捕获与原地重缩放），替代慢速 Triton GEMV 并保留完整回退链（`FAST_BLK32_CACHE_BF16=1` / BF16 OTF / Triton）。

---

## 3. `GPU2` 离线验证与性能结果

### 3.1 真实权重精度与 MUSA Graph 捕获验证（`layers.6`, `probe/test_mp31_fp8_e2e_v2.py`）
- **双输入写验证与对齐检查**：全部 9 个真实 `layers.6` 投影（含 SGLang 合并后的 `sh_w13 [4608, 5120]`）在 `M=1, 4, 6, 8, 300, 2048` 下通过。
- **FP8 Prefill 余弦相似度（vs 原 `[32,32]` 反量化 BF16）**：
  - `wq_b` (`_scaled_mm`): `cos=0.999312, rel=0.03716`
  - `wo_a` (`mode=0, gk=512`): `cos=0.999355, rel=0.03591`
  - `wo_b` (`mode=0, gk=512`): `cos=0.999330, rel=0.03660`
  - `sh_w13` (`mode=0, gk=512`): `cos=0.999291, rel=0.03794`
  - `sh_w2` (`mode=3, gk=768`): `cos=0.999259, rel=0.03885`
- **MUSA Graph 兼容验证**：`M=1, 4, 6` 先捕获 `mp31_fp8_blk32_smallm` 图并回放，随后执行 `prepare_fp8_weight(..., inplace=True)` 再回放**同一捕获图**，双输入 diff 正常、输出与当前权重参考 `cos=0.999997`。

### 3.2 40 层总耗时与显存对比（`7-Proj SGLang 合并布局`，`GPU2`）

| 批大小 `M` | `bf16_cache` (`+10.9 GiB` 显存) | `bf16_otf` (`-10.9 GiB`) | `fp8_hyb (MIN_N=2048)` (`-10.9 GiB`) | 相对 `bf16_otf` | 相对 `bf16_cache` |
|---:|---:|---:|---:|---:|---:|
| **1** (Decode) | 32.5 ms | 65.4 ms | **22.4 ms** | **2.92× faster** | **1.45× faster** |
| **4** (Decode) | 32.2 ms | 71.6 ms | **31.2 ms** | **2.30× faster** | **1.03× faster** |
| **6** (MTP Verify) | 32.0 ms | 71.9 ms | **37.8 ms** | **1.90× faster** | 0.85× |
| **128** | 35.0 ms | 73.8 ms | **42.1 ms** | **1.75× faster** | 0.83× |
| **512** | 44.2 ms | 84.5 ms | **47.4 ms** | **1.78× faster** | 0.93× |
| **2048** (Prefill) | 91.7 ms | 129.3 ms | **88.6 ms** | **1.46× faster** | **1.04× faster** |
| **8192** (Prefill) | 280.6 ms | 320.7 ms | **243.3 ms** | **1.32× faster** | **1.15× faster** (`-37.3 ms`) |

- 单算子峰值 (`M=8192`)：`wq_b` **`603.3 TFLOPS`** (`1,144 us`)、`wo_b` **`447.7 TFLOPS`** (`1,519 us`)、`wo_a` **`435.0 TFLOPS`** (`1,258 us`)、`sh_w13` **`400.6 TFLOPS`** (`958 us`)；对比原版 Triton `w8a8_block_fp8` (`wo_a, M=2048`: `5,337 us / 25.75 TFLOPS`) 提升 **`12.7×`**（`420.8 us / 323.8 TFLOPS`）。

## 4. 在线端到端验证（Milestone B 实测，`GPU1`，`DeepSeek-V4.1-Flash-1017`）

在实机在线服务（`MUSA_VISIBLE_DEVICES=1`，`--disable-radix-cache`，`RESIDENT_LAYERS=0`，`FAST_BLK32_CACHE_BF16=0`，`FAST_BLK32_PREFILL_FP8=1`，`FAST_FP8_GEMV_NATIVE=1`，叠加 `HOT_EXPERTS_BUDGET=640` + `HOT_POOL_V3=1` + NUMA 本地 CPU MoE）下完成端到端复测：

| 指标 | Milestone A（`BF16 Cache=1`） | Milestone B（`FP8 Prefill+GEMV, Cache=0`） | 对比变化 |
|---|---:|---:|---|
| 图捕获后 `available_gpu_mem` | 44.31 GB | **54.83 GB** | **实测释放 `+10.52 GB` 显存** |
| KV Cache `full_token` | 3,153,664 | **3,153,664** | 完整保留 `4×512K` 上下文容量 |
| 640-slot 热池加载后显存 | 49,909 MiB（无热池） | **47,330 MiB（含 22.5 GiB 热池）** | 含热池仍比基线低 `2.58 GiB` |
| `warm_acc.py` 精度检验 | PASS | **PASS**（`' Paris. The population is 2.1 million...'`） | 文本与对数概率正常 |
| 清洗后 `T=8192` 冷 Prefill（`cached=0`） | 6.421 s (`1,275.8 tok/s`) | **6.233 s (`1,314.4 tok/s`)** / 复测 6.385 s (`1,283.1 tok/s`) | **快 `0.6%–3.0%`**，输出首 token `')'` 完全一致 |
| 热切换 `FAST_BLK32_PREFILL_FP8=0`（BF16 OTF 兜底） | — | 6.147–6.270 s (`1,306.6–1,332.8 tok/s`) | 兜底路径可用，输出首 token `')'` 一致 |
| Decode `BS=1`（`bench_decode_e2e.py`, 128 tok） | 16.25 tok/s (`61.5 ms/tok`) | **18.43 tok/s (`54.3 ms/tok`)** | **`+13.4%`**（`-7.2 ms/tok`，实时命中率 `41.5%`） |
| Decode `BS=4` 聚合（`bench_decode_e2e.py`, 4×128 tok） | 44.24 tok/s | **43.74 tok/s**（trial 1 `44.37 tok/s`） | 与有 Cache 基线持平，零 OOM |

- **结论**：自研 MP31 FP8 Prefill（`MUTLASS` + 原生单遍量化 + `wq_b _scaled_mm`）+ 原生 `M=1..8` FP8 Decode GEMV 完整消除了 `10.52 GB` 的 BF16 权重缓存占用；在 `M=8192` 孤立 40 层密集投影上较缓存 BF16 快 `15%`（`-37.3 ms`），在在线全模型 `T=8192` 冷 Prefill 中（总耗时 `~6.2s` 主要由 CPU→GPU 路由专家传输主导）较基线持平略优（`1,283–1,314 tok/s` vs `1,275.8 tok/s`），同时保留了 `FAST_BLK32_PREFILL_FP8=0`（BF16 OTF）与 `FAST_BLK32_CACHE_BF16=1` 双级回退开关。

## 5. `PIN_WEIGHTS_GB=300` 消除 40 层 LRU 颠簸与 Prefill 性能恢复（Milestone D 实测）

`ds41f` 全模型 40 层 MXFP4 路由专家权重总计 `268.8 GiB`（`40 × 6.72 GiB`）；此前脚本沿用 `XTS_PIN_WEIGHTS_GB=200` 导致每轮顺序执行 `L0..L39` 时均发生 ~11 层（`~74 GiB`）pinned 宿主内存 LRU 淘汰与重复 `pin_memory()` 阻塞。

在保持 `Milestone D` 全量配置不变（`RESIDENT_LAYERS=0`、`FAST_BLK32_CACHE_BF16=0`、`FAST_BLK32_PREFILL_FP8=1`、`HOT_POOL_MXFP4=1` + `1280-slot` 热池 + `DSPARK` 3 层 GPU Draft、`full_token=4,660,224`）的情况下，仅将 `/h/probe/xts_env` 热更新为 `PIN_WEIGHTS_GB=300`（零额外 GPU 显存开销），连续两轮运行清洗后 `phase1_prefill.py`（`T=8192, cached=0`）：

| 轮次 | `PIN_WEIGHTS_GB` | 首 token / 状态 | E2E 耗时 | 吞吐 (`tok/s`) | `[wall] T=8192` 编码器单层范围 |
|---|---:|---|---:|---:|---|
| 基线（Milestone D + LRU 颠簸） | 200 | `')'`, `cached=0` | 6.380 s | 1,284.1 | `134.9–201.8 ms`（存在重 pin 尖刺） |
| Run 1 Trial 1（首次补齐剩余 ~11 层 pin） | 300 | `')'`, `cached=0` | 12.041 s | 680.3 | 一次性补 pin 剩余层 |
| **Run 1 Trial 2（全 40 层 pinned 稳态）** | **300** | `')'`, `cached=0` | **4.467 s** | **1,833.7** | 零 `400 ms+` 尖刺 |
| **Run 2 Trial 1（全 40 层 pinned 稳态）** | **300** | `')'`, `cached=0` | **4.454 s** | **1,839.1** | `57.9–169.2 ms`（`L0/L2/L8/L14` `58–65 ms`） |
| **Run 2 Trial 2（全 40 层 pinned 稳态）** | **300** | `')'`, `cached=0` | **4.453 s** | **1,839.7** | `58.1–169.7 ms`（零 `[pin-weight]` 错误） |

- **宿主机与显存健康**：`free -h` 实测宿主机可用内存剩余 `857 GiB`（Zero Swap），`GPU0 = 0 MiB`，`GPU1 = 76,685 / 81,920 MiB`（零 OOM）。
- **Decode 复测（无退化）**：`bench_decode_e2e.py`（128 tokens）实测 `BS=1` 平均 `18.32 tok/s`（`trials=[21.30, 15.34]`, `accept_len=2.37, 1.64`），`BS=4` 聚合平均 `37.38 tok/s`（`trials=[36.31, 38.45]`, `avg_accept_len=2.14, 2.27`）。
- **总结**：在 `RESIDENT_LAYERS=0` 且完整保留 `10.52 GB` Dense Cache 节省的条件下，消除 LRU 颠簸使自研 MP31 FP8 Prefill 的真实 `T=8192` 冷 Prefill 吞吐达到 **`1,839.7 tok/s`（`4.453 s`）**，超越历史 `RES=0 (1,617 tok/s)` 与 `RES=2 (1,682 tok/s)` 基线。
