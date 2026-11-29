# DeepSeek-V4.1-Flash (`ds41f`) MTT S5000 冷 Prefill 优化结案报告（V2）

> 测试条件：单卡 MTT S5000 (`TP=1`, `GPU1`, `80 GiB`), `T=8192`, **`--disable-radix-cache` 且每条请求断言 `cached_tokens == 0`**, `CED_REPLAY=1`（20 编码器层 `T=8192` + 20 SWA-128 尾层 `T=128`）, `PINW=600`。

## 1. 核心结果总览

| 档位 / 版本 | `VALID_A` 中位（峰值） | `VALID_B` 中位 | 相对 `1,002` / `908` 提升 | `full_token` KV 容量 | GPU1 显存已用 / 剩余 | 定位 |
|---|---:|---:|---:|---:|---:|---|
| DSH 交接基线 (`j426`) | `1,002 tok/s` (`8.18 s`) | — | `1.00×` | 1.47M | ~34 / ~46 GiB | 优化前（含 scale=0 静默 bug） |
| 真实尺度基线 (`ag09 0_base`) | `908.5 tok/s` (`9.02 s`) | `903.5 tok/s` | `1.00×` | 1.47M | 34.0 / 46.0 GiB | 修复数值正确性后的真实基线 |
| **纯算法（`RES=0`, `ag12`）** | **`1,617.4` (`1,621.6`) tok/s** (`5.05 s`) | **`1,591.5 tok/s`** | **`1.61×` / `1.78×`** | 1.47M | **33.9 / 46.1 GiB** | **零额外显存已超 `1,200–1,500` 目标** |
| **工程推荐（`RES=2`, `ag13`, `MEMFRAC=0.28`, `OP_TIMING=0`）** | **`1,682.0` (`1,691.8`) tok/s** (`4.84 s`) | **`1,660.1 tok/s`** | **`1.68×` / `1.85×`** | **3,036,160** (`>4×512K`) | **50.75 / 29.25 GiB** | **线上推荐：满足 `4×512K` KV + ~29 GiB decode 余量** |
| 高速平衡（`RES=4`, `ag12`） | `1,695.5` (`1,700.8`) tok/s (`4.82 s`) | `1,676.8 tok/s` | `1.69×` / `1.87×` | 1.47M | 62.8 / 17.2 GiB | 4 层常驻 (`L=0,5,10,15`) |
| 显存极限天花板（`RES=6`, `ag11`） | **`1,734.1` (`1,739.5`) tok/s** (`4.71 s`) | `1,710.1 tok/s` | `1.73×` / `1.91×` | 1.47M | 74.4 / 5.6 GiB | 极限吞吐（`RES=7` 触发 OOM） |

### 数值正确性与稳定性验收
- **真实英文推理验证**（`"Geography facts: ... The capital of France is"`, `T=80`, `cached_tokens=0`）：
  - 最终生产实例 `ag13` 输出 **`' Paris'`**（`logprob = -0.278`, `p = 75.7%`，第二候选 `\"` 仅 `-3.778`）。
- **多进程 & 连续压力稳定性**：
  - `ag11`（27/27 连续请求）、`ag12`（`RES=0/2/4` 24/24 请求）、`ag13`（10/10 生产态请求，含 5 连 `VALID_A` + 3 连 `VALID_B` + 英文）全程 **0 IMA、0 NaN、终态 `health=200`**。
  - `ag13` 当前仍在容器 `sgl52run` 的 `127.0.0.1:31010` 健康运行（`PID 21050`, `uptime load=32.78/26.88/24.74`）。

---

## 2. 关键优化清单（逐项对账）

1. **Dense Block-[32,32] FP8 替换（`FAST_BLK32=1`, `FAST_BLK32_MIN_T=1`）**：
   - `tools/musa_prefill_opt.py` 用实时 BF16 反量化 + 厂商 `F.linear` 替换 22–32 TFLOPS 的 Triton block-[32,32] FP8 GEMM（`1,809 ms → ~158 ms`，并绕过 `M<64` 时 `num_stages=3` 的 MUSA IMA 隐患）。
2. **mHC 算子融合（`MUSA_MHC=1`）**：
   - 接入 `mhc_post_split_h`（`724 → 24 ms`，峰值显存 `-2.68 GiB`）+ 单遍 Triton `_row_rsqrt_bf16_kernel` 与缓存 `bf16×2` 补偿 `torch.mm(..., out_dtype=fp32)`（`178 → 25.7 ms`）。
3. **2-Pass 零溢出稀疏 MLA（`MLA_2PASS=1`）**：
   - `patches/sparse_mla_kernels_j363.py` 分块 `T_CHUNK=2048`（480 MiB 临时缓冲）消除原单遍核 128 KB 寄存器溢出，`sparse_mla` 从 **`812 ms → 366 ms`（`2.22×`）**。
4. **MoE 计算与通信流水重构（`tools/qfnmx_cpu_moe.py`）**：
   - **融合 FP8 量化与 SwiGLU-clamp 核**（`MOE_FUSED_QUANT=1` + `SWIGLU_CLAMP=1`）+ **层内一次预量化**（`MOE_PREQUANT=1`，MUSA 用 `int32` 视图做 `index_select`）：`moe_gemm` 从 `985 ms → 474 ms`；
   - **合并散播**（`MOE_FUSE=1, MOE_IDXK=0`）：保留 `_scatter_batch_merged`、关掉触发 3,790 次 pageable 同步的 `_idx_fill_kernel`，`moe_scatter` 从 `362 ms → 176 ms`；
   - **大专家整块 2D FP8 GEMM**（`BIG_EXPERT_MM=1`）：`c > 512` 热门专家仅展开一次权重，调数 `1,737 → 500`，`moe_expand` `846 → 711 ms`；
   - **致密尾块连续 DMA（`TAIL_DENSE_MIN_HITS=256`）+ 全 39 次层切换 chunk-0 跨层预取（`MOE_CHUNK_PF=1, TAIL_CHUNK_PF=1`）**：消除 `T=128` 尾层 20,000+ 次零散 `copy_`，把 chunk-0 H2D 藏进 Attention；
   - **交错显存常驻编码器层（`RESIDENT_LAYERS=2`, `RESIDENT_RESERVE_GB=6.0`）**：`L=0, 10` 常驻（`13.4 GiB`），预留 `29.25 GiB` 给 decode 工作空间。

---

## 3. 顺带根治的 8 个关键正确性与 MUSA IMA Bug

详见 `dev-docs/MUSA_PERF_PITFALLS.md` §26–§28：
1. `/h/ids_20k.json` 含 `>= 129,280` 越界 token ID；
2. `_fp4_expand_kernel` 对有符号 `int8` 权重做负偏移 LUT 查表（损坏 43% 权重）；
3. `_scale_to_u8` 对 `float32` scale 取低字节导致全部 40 层 MoE 输出静默归零；
4. MoE 路径缺失 `swiglu_limit=10.0` 截断；
5. `_banded_sparse_mla_kernel` 缺少 `rows >= 0` 负索引守卫；
6. `candidate_blocks.py` 0-stride 3D `gather` + `topk(sorted=False)` 无界 `gather`（`L=24` IMA 真凶）；
7. `index_score_reduce.py` 在 MUSA 上误走 CUDA Triton `_reduce_32_heads` + `device.py` `async_h2d` 匿名 `pin_memory` 异步悬空指针；
8. `flash_mla_with_kvcache_musa` 缺少上界槽位清洗。

---

## 4. 工程推荐配置与回滚标记

- **启动参数**：`CED_REPLAY=1 PINW=600 MEMFRAC=0.28 bash /h/launch_pf1.sh`（自动带 `--disable-radix-cache --enable-decoder-swa-bounded-replay`）
- **热配置 `/h/probe/xts_env`**：
  ```ini
  GPU_PREFILL_CHUNK=64
  BMM_CHUNK=64
  MOE_FP8=1
  GPU_PREFILL_DOUBLE=1
  GPU_PREFILL_DEPTH=2
  DENSE_ALL=1
  MOE_FUSE=1
  MOE_IDXK=0
  OP_TIMING=0
  FAST_BLK32=1
  FAST_BLK32_MIN_T=1
  MUSA_MHC=1
  TAIL_COMPACT=1
  TAIL_DENSE_MIN_HITS=256
  TAIL_CHUNK_PF=1
  MLA_2PASS=1
  MOE_FUSED_QUANT=1
  MOE_PREQUANT=1
  MOE_EXPAND=1
  BIG_EXPERT_MM=1
  MOE_CHUNK_PF=1
  RESIDENT_LAYERS=2
  RESIDENT_RESERVE_GB=6.0
  SWIGLU_CLAMP=1
  MUSA_SAFE_FIX=1
  SAFE_IDX_REDUCE=1
  SYNC_MODE=0
  ```
- **关键 Git 回滚标签（`exp/causal-dump`）**：
  - `prefill-base-1002tps` (`9f171aa`): DSH 交接基线
  - `prefill-opt-b1-impl` (`9a4a926`): `FAST_BLK32` + `MUSA_MHC` + 显存常驻框架
  - `prefill-opt-b2-wave2` (`4f65010`): `MLA_2PASS` + 融合 FP8 量化核
  - `prefill-fix-fp4-int8-lut` (`9623458`): 修复 `int8` LUT 负偏移
  - `prefill-fix-f32-scale-e8m0` (`34f4528`): 修复 `float32` scale 零化
  - `prefill-fix-mla-neg-idx` (`3422585`): 修复稀疏 MLA `-1` 越界
  - `prefill-opt-swiglu-syncdiag` (`767f0b4`): 补齐 `swiglu_limit=10.0`
  - `prefill-fix-musa-ima-rootcauses` (`73ddb1e`): 根治 `L=20/L=24` 5 条 MUSA IMA 根因
  - `prefill-opt-lut2-taildense-bigmm` (`ccfbd54`): 致密尾块连续 DMA + 尾层预取 + `BIG_EXPERT_MM` 融合量化
  - `prefill-final-1682tps`: 最终文档与验收收口
