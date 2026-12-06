# Qwen4-35B-A3B-NVFP4 MTT S5000 (GPU 4) 性能优化与 FP8 KV 工程实测报告 (2026-12-06)

> **证据边界声明**：本文档所有数值均严格区分来源：`[实测]` 为本会话在 `musa`（MTT S5000）GPU 4 或本工作树直接命令/日志观测结果；`[源码]` 为直接读取源码所得参数、内核逻辑或配置字段；`[理论下限]` 为基于数据量与硬件规格算术推导结果。

---

## 1. 优化总览与核心收益 (`[实测]`)

在 `feat/qwen4-s5000` 工作树下，保持官方模型文件 `RadixArk/Qwen4-35B-A3B-NVFP4`（`config.json` 与权重）零修改，仅使用 **GPU 4**（容器 `qwen4-s5000-gpu4`，端口 `31040`，独立目录 `musa:/home/mccuseradmin/s5000/sgl-qwen4-s5000` 与 `musa52_qwen4_so`），完成了从 **Non-MTP (`fp8_e4m3` KV + `triton_tc` QSA)** 到 **`NEXTN` BS-Adaptive MTP (`fp8_e4m3` KV + `triton_tc` QSA)** 的全链路性能优化与稳定性修复：

1. **单路端到端 Decode 吞吐**：
   - `bench_qwen4_s5000.py`（`1,966 tok` prompt）：从 12-04 基线 **`41.61–41.97 tok/s`**（`TPOT = 23.83–24.03 ms`）提升至 **Milestone A3（Non-MTP + `fp8_e4m3` KV）`53.48–53.65 tok/s`**（`+28.4%`，`TPOT = 18.64 ms`）与 **Milestone B（`NEXTN` MTP + `fp8_e4m3` KV）`62.92–63.22 tok/s`**（**`+51.2%` vs 12-04**，`TPOT = 15.82 ms`）。
   - `bench_qwen4_s5000_full.py`（`~2,211 tok` prompt）：Milestone B 在调优前后实测均速分别达到 **`71.05 tok/s`**（峰值 `72.74 tok/s`，`TPOT = 14.08 ms`）与 **`64.67 tok/s`**（首轮 `67.90 tok/s`，`TPOT = 15.48 ms`）。
2. **高并发与 Prefill 全面加速**：
   - **Brief 高并发（端到端含 Prefill）**：`bs=4` 从 `75.51 tok/s` 提至 **`134.08 tok/s`**（**`+77.6%`**，Milestone B）；`bs=8` 在 Milestone A3（Non-MTP FP8）达 **`158.32 tok/s`**（**`+65.4%`**），Milestone B 达 **`147.76 tok/s`**（**`+54.4%`**）。
   - **Full Sweep 高并发（含 `~2,211 tok` 唯一无缓存 Prefill）**：`bs=64` 在 Milestone A3 达 **`224.90 tok/s`**（日志纯 Decode 阶段稳定 **`407–416 tok/s`**），Milestone B 达 **`222.77 tok/s`**（日志纯 Decode 阶段峰值 **`421.84 tok/s`**）。
   - **Prefill 吞吐**：Brief `2048 (7,767 tok)` 从 `2,102.8 tok/s` 提至 **`3,698.1 tok/s`**（**`+75.9%`**，Milestone A3）；`16384 (77,836 tok)` 冷启大上下文 Prefill 实测 **`3,056.9 tok/s`**（A3）与 **`2,829.3 tok/s`**（B）。
3. **MP31 原生 FP8 (`fp8_e4m3` & `fp8_e5m2`) QSA 与显存容量翻倍**：
   - 新增 Triton Tensor-Core 直读 Paged QSA 内核 `_mp31_paged_qsa_split_tc_kernel`，在 `slen=4096, topk=2048` 非连续页表测试下，相对原 `packed` 路径提速 **`6.97x–7.82x`（B=1）**、相对 `.mu` SIMT 实现提速 **`3.45x`（`fp8_e4m3`, B=1）**，`fp8_e4m3` 与 `fp8_e5m2` 在 `B=1,4,8,16,32,64` 全尺寸均达到 **`cos_vs_deq = 1.000000, max_diff = 0.00000, graph = EXACT`**。
   - **FP8 KV Pool 容量**：Non-MTP 下 KV 池从 BF16 `2,073,664 tokens`（`max_req=64`）翻倍至 **`4,121,088 tokens`**；启用 `NEXTN` 自适应 MTP（含 Draft KV 池与 `6.99 GB` Mamba verify 缓存）后仍保底 **`3,616,064 tokens`**（12-04 BF16 `2,246,976 tokens` 的 **`1.61x`**）。
4. **解决 `NEXTN` MTP `TARGET_VERIFY` 变长 Padding IMA（`err 700`）根因**：
   - 修复 GDN 变长 verify（`causal_conv1d_update` 与 `fused_sigmoid_gating_delta_rule_update`）及 QSA Combine 在 padded 空行留存 Arena 未初始化 `NaN` 字节 → `topk_gating.mu` 输出 `topk_ids = 0x7fffffff` → MoE 越界触发 IMA 的顽固缺陷，并同步修复 PLE CUDA Graph 回放状态槽位刷新问题。
   - 修复后，`bs=8` 混长（`24/48/72/96`）与 `bs=64` 混长（`16/32/48/64`）高并发排空压测均 **一次 200 OK 通过、零报错**。

---

## 2. 架构特性、硬件约束与 MP31 Roofline 分析 (`[源码]` / `[理论下限]` / `[实测]`)

### 2.1 硬件规格与模型负载 `[源码]`
- **MTT S5000 (`mp_31`)**：`81,920 MiB` HBM（`mthreads-gmi` 标称 `1600GBps`），微基准脚本参考实测 STREAM 持续带宽 **`1,297.0 GB/s`**、理论峰值 `1,638.0 GB/s`，BF16 张量算力 **`397.0 TFLOPS`**、FP8 张量算力 **`703.0 TFLOPS`**（来源：[test_qwen4_nvfp4_s5000.py](../tools/test_qwen4_nvfp4_s5000.py)、[test_qwen4_s5000_opt_units.py](../tools/test_qwen4_s5000_opt_units.py)）。
- **Qwen4-35B-A3B-NVFP4 模型权重与单步访存字节**：
  - 40 层混合主干：`30` 层 `GatedDeltaNet` + `10` 层 `QSA`（`num_q_heads=16, num_kv_heads=2, head_dim=256, topk=2048`）；每层 `MoE` 为 `E=256, H=2048, I=512, topk=8`（NVFP4 group=16）+ 1 个 BF16 `shared_expert`；`lm_head` 为 `(248320, 2048)`（`1.017 GB` BF16 → `0.509 GB` Rowwise FP8）；Layer 1 PLE `F8_E4M3` 词表 `19.1 GiB` 常驻主机 pinned 内存 `[实测]`。
  - **单 token 活跃访存 (`[理论下限]`)**：
    - 40 层 routed MoE（`8` 个活跃专家 × `3 × 512 × 2048 × 0.5625 B` = `13.50 MiB/layer`）合计 `540 MiB`；叠加 GDN / QSA 线性层、`lm_head` FP8（`0.474 GiB`）、shared experts 与 `fp8_e4m3` KV（`2048` sparse tokens × `2 heads × 256 dim × 2 (K+V) × 1B = 2.00 MiB/层 × 10层 = 20 MiB`），`bs=1` 单步活跃访存约 `~1.8–2.1 GB`。
    - 若按 `1,297 GB/s` 实测极限估算，单步 Non-MTP `bs=1` 的 **纯带宽下限** 约为 `~1.5–1.6 ms/tok`，而实际受限于小矩阵启动延迟、GDN/PLE 串行依赖及 kernel 带宽利用率（如 NVFP4 GEMV `M=1` 实测 `53.4 us/layer`, `265.3 GB/s`, 40L 合计 `2.13 ms` `[实测]`），Non-MTP 峰值为 **`52.66–53.65 tok/s`**（`18.64–18.99 ms/tok` `[实测]`）。

### 2.2 为什么必须采用 BS-Adaptive MTP？`[实测]`
- **低并发 (`bs = 1..8`) — 带宽受限区间**：当 `bs=1` 引入 `NEXTN`（`steps=3`, 每次验证 `draft_token_num=4` 个 token）后，大权重只需读取 1 次即可并行验证 4 个 token，`accept_len` 实测 **`2.55–2.83`** `[实测]`，使单路生成吞吐从 `53.5 tok/s` 直接跃升至 **`62.92–72.74 tok/s`**；`bs=4` 端到端从 `117.54 tok/s` 升至 **`127.34–134.08 tok/s`**。
- **高并发 (`bs >= 16`) — 算力与状态拷贝饱和区间**：当 `bs=16` 并运行 `steps=3` 时，每次 `TARGET_VERIFY` 需前向 `M = 16 × 4 = 64` 个 token（跨过 NVFP4 GEMV 阈值 `M <= 32` 退回 BF16 反量化路由，同时还需额外执行 `3` 次 draft step 与 `extra_buffer` Mamba 状态拷贝），导致初版 `qwen4_s5000_adaptive_mtp.json`（`12:[1,3], 24:[0,1], 32:[0]`）在 `bs=16` 端到端吞吐仅为 `171.61 tok/s`（低于 Non-MTP A3 的 `189.59 tok/s`）。按计划将 `16` 以上直接切为 `steps=0`（`"1": [3], "12": [1, 3], "16": [0]`）后，`bs=16` 端到端立刻回升至 **`183.73 tok/s`**（`+12.12 tok/s`），且全曲线在保持 `bs=1..4` MTP 爆发力的同时，`bs=16..64`（`183.73 / 195.99 / 222.77 tok/s`）几乎零损耗对齐纯 Non-MTP 峰值！

---

## 3. 核心 Kernel 与系统级优化详述 (`[源码]`)

### 3.1 MP31 直读 Paged Tensor-Core Triton QSA (`triton_tc` + 原生 FP8 E4M3/E5M2)
- **文件与符号**：[s5000_qwen4_opt.py](../src/python/sglang/srt/layers/s5000_qwen4_opt.py)（`_mp31_paged_qsa_split_tc_kernel`, `_mp31_paged_qsa_combine_kernel`, `mp31_qsa_paged_sparse_decode`）、[patch_sglang_qwen4_s5000.py](../tools/patch_sglang_qwen4_s5000.py)（Patch 25a/25b/25c/26a/26b/26c）及保留回退 `.mu` 实现 [mp31_qsa_paged_decode.mu](../tools/csrc/mp31_qsa_paged_decode.mu)。
- **关键设计**：
  1. 绕开原先 `qsa/sparse_attn.py` 中 `qwen_sparse_kv_extraction_compact_triton` + `sparse_gqa_packed_decode_triton` 的中间 `pk/pv` 拷贝与重排开销，直接按 `req_to_token[req_idx, topk_idx]` 从全局分页 K/V 池按 Split-KV 分片读取。
  2. 以张量真实 dtype（`torch.bfloat16` / `torch.float8_e4m3fn` / `torch.float8_e5m2`）传参（不视图转为 `uint8`），利用 Triton `tl.load(...).to(tl.bfloat16)` + MP31 Tensor Core `tl.dot(q_scaled, k_tile)` 与 `tl.dot(p.to(tl.bfloat16), v_tile, ...)` 协同在线 Softmax 归约（`exp2`/`log2`）；`BF16` 使用 `BLOCK_N=64`，`fp8_e4m3`/`fp8_e5m2` 使用 `BLOCK_N=32`，`num_warps=4, num_stages=1`，配合预先分配的全局共享 `PartO`/`PartLse`（`_QSA_SCRATCH`）。
  3. 适配 MUSA Triton 3.2 不支持内核 tuple-of-tuples 参数的限制（Patch 26a/26b），将 `qsa/graph_metadata.py` 中的 `_qsa_draft_graph_metadata_kernel` 改写为 MUSA 专用的逐 step 循环调用 `_qsa_graph_row_metadata_kernel` 并开启 GPU 侧 QSA 图元数据更新；补全 `EagleDraftCudaGraphRunner` 与 `EagleDraftExtendCudaGraphRunner` 的 `num_padding=bs - raw_bs` 透传（Patch 26c, 27e）。

### 3.2 NVFP4 MoE 小 batch `v2` 与大 batch 零同步 Triton 路由
- **文件**：[musa_nvfp4_moe.mu](../tools/csrc/musa_nvfp4_moe.mu)、[s5000_qwen4_opt.py](../src/python/sglang/srt/layers/s5000_qwen4_opt.py)（`ensure_nvfp4_large_m_scratch`, `musa_nvfp4_large_m_forward`）。
- **小 batch (`M <= XTS_NVFP4_GEMV_MAX_M=32`)**：`musa_nvfp4_moe_forward_v2` 采用 `RN=2` 寄存器复用型 Gate+Up SwiGLU 内核（每个 warp 处理 2 行、共享 4 次 `uint4` 激活加载与 LUT，CTA 数减半）以及转置 Shared Memory 预缩放 Down-proj 内核 `nvfp4_down_det_smem_kernel<2>`。
- **大 batch (`M > 32`)**：使用全模型共享 `1.50 GiB` 显存复用池（`E=256, H=2048, I=512` BF16 暂存 + `active_mask`），通过 `musa_nvfp4_mark_active_experts` + `musa_nvfp4_dequant_experts_bf16` 全程 GPU 零 CPU 同步反量化活跃专家，再接入 SGLang Triton `fused_experts`，相比原先每层同步 `torch.mm` 路径使 `M=512` 微基准从 `3.04 ms/layer` 降至 **`2.02 ms/layer`**（端到端 Prefill 提速高达 `+75.9%`）。

### 3.3 `lm_head` Rowwise FP8 量化与 MTP 权重加载期 NVFP4 量化
- **`lm_head` Rowwise FP8**：`quantize_lm_head_rowwise_fp8_s5000` 将 `(248320, 2048)` BF16 权重按行离线量化并就地替换释放，实测占用从 **`1.017 GB` 降至 `0.509 GB`** `[实测]`，前向由 `S5000RowwiseFp8LinearMethod`（`512` 行图友好静态缓冲 + `mp31_quant_act_rowwise_bf16` + `torch._scaled_mm`）执行。
- **MTP `mlp.experts` 加载期 NVFP4 量化**：`quantize_qwen4_mtp_s5000` 在模型加载后调用 `musa_nvfp4_quant_mat` 将原本 BF16 的 `mtp.layers.0.mlp.experts`（`E=256, H=2048, I=512`）在 GPU 端原地量化为 NVFP4，实测权重显存从 **`1.611 GB` 压降至 `0.453 GB`**（净省 **`1.158 GB`** `[实测]`），并挂载 `S5000MtpNvFp4MoEMethod` 直接复用靶机小 batch `v2` 与大 batch Triton MoE 快路径。

### 3.4 `NEXTN` 变长 Padding `TARGET_VERIFY` IMA（`err 700`）根因剖析与 5 项修复 (`[源码]` / `[实测]`)
- **故障链条 (`[源码]` 定位)**：当并发请求陆续结束触发混长排空，或启用 `TARGET_VERIFY` MUSA Graph Padding（`raw_bs < bs`, `num_padding > 0`）时：
  1. `hybrid_linear_attn_backend.py` 将 padded 请求的 `mamba_cache_indices` 置 `-1` 且 `query_start_loc` 上该行长度为 `T = 0`。
  2. `causal_conv1d_update`（`out = torch.empty_like(x)` 并在 `conv_state_batch_coord == pad_slot_id` 提前 return）与 `fused_sigmoid_gating_delta_rule_update`（`o = q.new_empty(...)` 并在 `T=0` 时跳过主循环）均未清零 padded 行输出，遗留 MUSA Graph Arena 原始脏字节（BF16 下大量表现为 `NaN`）。
  3. 同样地，QSA Combine 若 `PartO` 初始化为随机脏数据而仅依赖 `s_mask` 掩码加载，在 `w == 0.0` 时计算 `NaN * 0.0` 在 IEEE-754 下仍产生 `NaN`。
  4. `NaN` 隐状态传播至 `topk_gating.mu:68`，由于 `NaN == NaN` 恒为 `false`，`warp_argmax` 向 `topk_ids` 写入 `0x7fffffff`（`2,147,483,647`），随后在 MoE 内核按 `e` 索引权重直接越界 `+2.25 TiB` 触发非法访存（`err 700`）。
- **5 项精确修复（均已实测通过边界检查及 `MIXED_BS8`/`MIXED_BS64` 压测）**：
  - Patch 27a (`causal_conv1d_update_zero_pad`) 与 Patch 27b (`gdn_verify_zero_varlen_out`)：在带 `pad_slot_id` / `cu_seqlens` 的 varlen verify 路径以 `zeros_like` / `new_zeros` 分配输出，确保 `T=0` / padded 行严格输出 `0`。
  - `_get_qsa_scratch` 零/`-inf` 初始化 + `_mp31_paged_qsa_combine_kernel` 使用 `valid_s = s_mask & (w > 0.0)` 掩码加载 `PartO`，杜绝 `NaN * 0.0`。
  - Patch 27c + `S5000MtpNvFp4MoEMethod` + [musa_nvfp4_moe.mu](../tools/csrc/musa_nvfp4_moe.mu)：保持外部 C ABI 参数数量不变，通过 `topk | (E << 16)` 打包专家数上界 `max_e`，在 `v1`/`v2` Gate+Up 与 Down 内核增加 `e < 0 || e >= max_e` 越界防御。
  - Patch 27d (`hybrid_linear_attn_refresh_ple_slots`) + Patch 27e (`eagle_draft_extend_cg_num_padding`)：在图回放 `init_forward_metadata_out_graph` 时同步更新 `_qfnmx_slots_buf`（`mamba_cache_indices.clamp(min=0)`），确保 PLE ShortConv/N-gram 槽位始终一致；向 `EagleDraftExtendCudaGraphRunner` 的 `fb_view` 补充传递 `num_padding=bs - raw_bs`。

---

## 4. 完整 `[实测]` 实验与基准数据矩阵

### 4.1 MP31 Direct Paged QSA 单元测试与 L2-Cold 时延 ([test_mp31_qsa_fp8_unit.py](../tools/test_mp31_qsa_fp8_unit.py), `slen=4096, topk=2048` `[实测]`)

> 含 `B=1..64` 非连续页表乱序打散、末尾 `-1` 无效位置注入、`bf16`/`fp8_e4m3`/`fp8_e5m2` 三格式精度比对与 MUSA Graph 捕获回放精确性校验。所有 `B` 下 `fp8_e4m3` 与 `fp8_e5m2` 均满足 **`cos_vs_deq = 1.000000`、`max_diff = 0.00000`、`graph = EXACT`**。

| Batch (`B`) | BF16 `cos` | `packed` (us) | `.mu` BF16 (us) | `triton_tc` BF16 (us) | 提速 (`vs packed`) | `fp8_e4m3` `.mu` (us) | `fp8_e4m3` `triton_tc` (us) | `fp8_e5m2` `.mu` (us) | `fp8_e5m2` `triton_tc` (us) | FP8 精度 (`cos_vs_deq / max_diff / graph`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | `0.999998` | `1298.0` | `362.7` | **`166.0`** | **`7.82x`** | `626.6` | **`181.7`** (`7.14x`) | `531.5` | **`186.1`** (`6.97x`) | `1.000000 / 0.00000 / EXACT` |
| **4** | `0.999997` | `1377.9` | `602.7` | **`193.5`** | **`7.12x`** | `1066.8` | **`226.3`** (`6.09x`) | `947.3` | **`234.0`** (`5.89x`) | `1.000000 / 0.00000 / EXACT` |
| **8** | `0.999997` | `1339.8` | `592.9` | **`255.2`** | **`5.25x`** | `1081.4` | **`327.7`** (`4.09x`) | `1095.4` | **`329.6`** (`4.06x`) | `1.000000 / 0.00000 / EXACT` |
| **16** | `0.999997` | `1441.8` | `—` | **`367.6`** | **`3.92x`** | `—` | **`508.4`** (`2.84x`) | `—` | **`513.8`** (`2.81x`) | `1.000000 / 0.00000 / EXACT` |
| **32** | `0.999997` | `2746.1` | `—` | **`559.9`** | **`4.90x`** | `—` | **`872.6`** (`3.15x`) | `—` | **`873.3`** (`3.14x`) | `1.000000 / 0.00000 / EXACT` |
| **64** | `0.999997` | `2666.1` | `—` | **`765.0`** | **`3.48x`** | `—` | **`1304.1`** (`2.04x`) | `—` | **`1304.4`** (`2.04x`) | `1.000000 / 0.00000 / EXACT` |

- **补充边界测试 (`[实测]`)**：
  - `BOUNDARY_NVFP4_OOB_GUARD_PASS=1`：`topk_ids[4:, :] = 0x7fffffff` 传入 `musa_nvfp4_moe_forward(..., topk | (E << 16))` 无崩溃且 padded 行严格全 `0`。
  - `BOUNDARY_QSA_NAN_SCRATCH_PASS=1`：`PartO/PartLse` 全填 `NaN`、后 4 行 `seq_len=0` 调用 `mp31_qsa_paged_sparse_decode` 输出全有限值且 `seq_len=0` 行全 `0`。
  - `test_qwen4_nvfp4_s5000.py`（`XTS_QWEN4_S5000_OPT=0` 离线回归）：`ALL OFFLINE TESTS PASSED`（`M=512` `2.02 ms/layer`、`PLE host_embedding_gather cos=0.999999 rel=0.00265`）。

### 4.2 在线端到端性能演进对比（12-04 基线 → A → A2 → A3 → B `[实测]`）

> 说明：Brief 使用 [bench_qwen4_s5000.py](../tools/bench_qwen4_s5000.py)（Prompt `1,966 tok`, `gen=256`, salted 无缓存）；Full Sweep 使用 [bench_qwen4_s5000_full.py](../tools/bench_qwen4_s5000_full.py)（Prompt `~2,211 tok`, `gen=256`, 指标按总请求墙钟时间统计，**包含全量无缓存 Prefill 耗时**；另同步列出调度日志观测到的稳态纯 Decode 吞吐供参考）。

| 指标 / 场景 | 12-04 基线<br>(BF16 KV, `max_req=32`) | **Milestone A**<br>(Opt + BF16 KV) | **Milestone A2**<br>(Opt + `.mu` FP8 KV) | **Milestone A3**<br>(Opt + `triton_tc` FP8 KV) | **Milestone B (初版)**<br>(`MTP` + `16:[1,3]`) | **Milestone B (最终调优)**<br>(`MTP` + `16:[0]`) |
|---|---|---|---|---|---|---|
| **KV 类型 / 容量 (tokens)** | BF16 / `2,246,976` | BF16 / `2,073,664` | `fp8_e4m3` / `4,147,328` | `fp8_e4m3` / **`4,121,088`** | `fp8_e4m3` / `3,616,064` | `fp8_e4m3` / **`3,616,064`** |
| **靶机权重+暂存 / Draft 权+态** | `22.40 GB` / `—` | `23.92 GB` / `—` | `23.92 GB` / `—` | `24.17 GB` / `—` | `24.17 GB` / `1.94+3.09 GB` | `24.17 GB` / `1.94+3.09 GB` |
| **Brief `bs=1` (`1966 tok`)** | `41.97 / 41.61` | `50.76 / 50.85` | `42.80 / 42.59` | **`53.48 / 53.65`** | **`62.92 / 63.45`** | **`62.92 / 63.22`** (`15.82 ms`) |
| **Brief `bs=4` (端到端)** | `75.51 tok/s` | `101.83 tok/s` | `76.96 tok/s` | **`117.54 tok/s`** | `127.34 tok/s` | **`134.08 tok/s`** (`+77.6%`) |
| **Brief `bs=8` (端到端)** | `95.70 tok/s` | `143.69 tok/s` | `102.28 tok/s` | **`158.32 tok/s`** (`+65.4%`) | `146.70 tok/s` | **`147.76 tok/s`** (`+54.4%`) |
| **Brief Prefill `2048` (`7767 tok`)** | `2,102.8 tok/s` | `3,465.0 tok/s` | `3,681.2 tok/s` | **`3,698.1 tok/s`** (`+75.9%`) | `3,409.0 tok/s` | **`3,466.5 tok/s`** (`+64.9%`) |
| **Brief Prefill `4096` (`15531 tok`)** | `2,132.6 tok/s` | **`3,503.7 tok/s`** | `3,410.6 tok/s` | `3,449.8 tok/s` (`+61.8%`) | `3,158.2 tok/s` | `3,182.3 tok/s` (`+49.2%`) |
| **Full `bs=1` AVG (`~2211 tok`)** | `—` | `49.83 tok/s` | `41.62 tok/s` | `52.66 tok/s` | **`71.05 tok/s`** (峰值 `72.74`) | **`64.67 tok/s`** (`rep0=67.90`) |
| **Full `bs=2` (端到端)** | `—` | `65.46 tok/s` | `54.30 tok/s` | `73.41 tok/s` | **`94.64 tok/s`** (`acc=2.83`) | **`88.79 tok/s`** (`acc=2.69`) |
| **Full `bs=4` (端到端)** | `—` | `94.40 tok/s` | `72.95 tok/s` | `110.54 tok/s` | **`122.83 tok/s`** (`acc=2.69`) | **`119.14 tok/s`** (`acc=2.57`) |
| **Full `bs=8` (端到端)** | `—` | `123.19 tok/s` | `101.83 tok/s` | **`147.32 tok/s`** | `131.35 tok/s` (`acc=2.55`) | `131.28 tok/s` (`acc=2.61`) |
| **Full `bs=16` (端到端)** | `—` | `168.30 tok/s` | `124.06 tok/s` | **`189.59 tok/s`** | `171.61 tok/s` (`acc=2.77`) | **`183.73 tok/s`** (`acc=1.00`) |
| **Full `bs=32` (端到端)** | `—` | `179.58 tok/s` | `130.90 tok/s` | **`203.63 tok/s`** | `196.08 tok/s` | **`195.99 tok/s`** |
| **Full `bs=64` (端到端)** | `—` | `220.18 tok/s` | `141.01 tok/s` | **`224.90 tok/s`** | `222.16 tok/s` | **`222.77 tok/s`** |
| **Full Cold Prefill `2K / 4K / 8K / 16K`** | `—` | `1771* / 3341 / 3381 / 2958` | `3526 / 3329 / 3176 / —` | **`3609 / 3377 / 3191 / 3057`** | `3264 / 3117 / 2949 / 2829` | `3280 / 3090 / 2945 / 2829` |
| **日志纯 Decode 稳态峰值 (`bs=8/16/32/64`)** | `—` | `—` | `—` | `200 / 286 / 320 / 416` | `193 / 284 / 312 / 420` | `184 / 283 / 311 / 422` |

> \* 注：Milestone A `Prefill target=2048` 首次运行含 `10.019 s` 冷编译抖动（第 2–3 次分别为 `2.399 s` 与 `2.403 s`）。

### 4.3 正确性、长上下文、混长排空与自适应切换实测 (`[实测]`)

| 测试项 | 验证标准 | Milestone B 最终实测结果 | 状态 |
|---|---|---|---|
| **C1–C4 正确性套件** | `37*43+128=1719`、MoE 中文问答、`is_palindrome` 代码、`~2.27K` 大海捞针 | 全部输出精确完整；C1 `TTFT=226.9ms`（12-04 为 `2702.8ms`），total `4.03s` | **PASS** |
| **超分块 Needle (`11,581 tok`)** | 超越 `--chunked-prefill-size 8192` 的 `fp8_e4m3` 长上下文检索 | 精确命中 `MULTICHUNK_CALIBRATION_KEY_SIGMA7381`，`TTFT=3591.8ms`, wall `3.80s` | **PASS** |
| **`temp=0` 确定性 (`len=128`)** | 两次相同输入生成 token 逐位一致 | `exact_match=True`, `len=(128, 128)`, `accept_len=2.61` | **PASS** |
| **混长排空 `bs=8` (`[24,48,72,96...]`)** | `ignore_eos=True` 验证 padded `TARGET_VERIFY` 零 IMA | 8/8 HTTP 200 OK，`624 tok / 4.47s = 139.75 tok/s`，`/health=200` | **PASS** |
| **混长排空 `bs=64` (`[16,32,48,64]*16`)** | 满并发多波次退出重排与图切换稳定性 | 64/64 HTTP 200 OK，`2560 tok / 7.18s = 356.53 tok/s`，`/health=200` | **PASS** |
| **自适应切换 `bs=1 → 32 → 1`** | `Switch adaptive runtime state: 3 -> 0 -> 3` 并验证恢复效率 | `pre-bs1=67.77` → `mid-bs32=143.63` → `post-bs1=65.62 tok/s` (`accept_len=2.42`) | **PASS** |
| **GPU 4 资源与隔离核验** | `mthreads-gmi -i 4`、`ps` RSS、日志错误扫描与 GPU 0–3 `:31004` 核验 | 显存 `79895 / 81920 MiB`（`available_gpu_mem=5.47 GB`），Scheduler RSS `25.93 GB`（含 `19.1 GiB` PLE），日志 `NO_ERRORS_IN_MTP_LOG=1`，`:31004` 全程 `HTTP 200` | **PASS** |

---

## 5. `48 GiB` 显存 SKU 部署可行性预算 (`[理论下限]` + `[实测]` 数据推算)

基于 GPU 4 实测显存账本，评估将相同优化方案迁移到 **48 GiB (`49,152 MiB`) 单卡** 的显存约束与建议配置：

| 组件 | GPU 4 (`80 GiB`) MTP 实测 `[实测]` | `48 GiB` Non-MTP (`fp8_e4m3` KV) 预算 | `48 GiB` `NEXTN` MTP (`fp8_e4m3` KV, `max_req=16`) 预算 | 说明 |
|---|---:|---:|---:|---|
| 靶机权重（含 Rowwise FP8 `lm_head`）+ `1.50 GiB` MoE 复用池 | `24.17 GB` | `~24.17 GB` | `~24.17 GB` | 若大 M MoE 改为按层小池可再省 `~1.0 GB` |
| MTP Draft 模型（NVFP4 量化后） | `1.94 GB` | `0` | `1.94 GB` | 若 `lm_head` 完全与靶机权重共享 |
| Mamba 状态 + Verify 缓存 | `6.99 GB` (`max_req=64`) | `~1.00 GB` (`max_req=16`) | `~1.75 GB` (`max_req=16`) | 正比于 `max_running_requests` |
| MUSA Graph（含自适应多态）+ Workspace | `~1.5–1.8 GB` | `~0.85 GB` | `~1.50 GB` | 捕获档位可精简为 `1,2,4,8,16` |
| **可分配给 `fp8_e4m3` KV 显存** | **`37.92 GB`** (`34.48 + 3.44`) | **`~16–18 GB`** | **`~14–15 GB`** | 假设预留 ~`3 GB` PyTorch/碎片余量 |
| **估算 KV 容量 (`tokens`)** | **`3,616,064`** | **`~1.6M–1.8M tokens`** | **`~1.3M–1.4M tokens`** | **完全可行**；若仍用 BF16 KV 仅约 `~700K–850K` |

> 结论：得益于 Rowwise FP8 `lm_head`（`1.017 -> 0.509 GB`）、MTP NVFP4 量化（`1.611 -> 0.453 GB`）与 MP31 原生 `fp8_e4m3` KV，即使在 **48 GiB 单卡** 上限约束下（配合 `--max-running-requests 16`），Non-MTP 与 `NEXTN` MTP 模式均可保留超过 **`1.3M` sparse KV tokens** 并实现单卡高吞吐部署。

---

## 6. 一键构建、测试与上线复现指令

1. **同步并在 `qwen4-s5000-gpu4` 内核构建 MUSA `.so` 与幂等 SGLang 补丁**：
   ```bash
   docker exec qwen4-s5000-gpu4 bash -lc '
     export MUSA_HOME=/opt/musa52/musa PATH=/opt/musa52/musa/bin:$PATH
     "$MUSA_HOME/bin/mcc" -O3 -std=c++17 -fPIC -shared --offload-arch=mp_31 \
       -I"$MUSA_HOME/include" /h/sgl-qwen4-s5000/tools/csrc/musa_nvfp4_moe.mu \
       -L"$MUSA_HOME/lib" -Wl,-rpath,"$MUSA_HOME/lib" -lmusart -lmusa \
       -o /h/musa52_qwen4_so/libmusa_nvfp4_moe.so
     python3.10 /h/sgl-qwen4-s5000/tools/patch_sglang_qwen4_s5000.py \
       --sglang-root /h/sgl-qwen4-s5000/python/sglang --check
   '
   ```
2. **离线单元测试（需在无在线服务抢占 GPU 4 时运行）**：
   ```bash
   docker exec qwen4-s5000-gpu4 bash -lc '
     export MUSA_HOME=/opt/musa52/musa PATH=/opt/musa52/musa/bin:$PATH
     export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
     export PYTHONPATH=/opt/py52:/h/sgl-qwen4-s5000/python QFNMX_SO_DIR=/h/musa52_qwen4_so
     XTS_QWEN4_S5000_OPT=1 python3.10 -u /h/sgl-qwen4-s5000/tools/test_mp31_qsa_fp8_unit.py
     XTS_QWEN4_S5000_OPT=0 python3.10 -u /h/sgl-qwen4-s5000/tools/test_qwen4_nvfp4_s5000.py
   '
   ```
3. **启动 GPU 4 在线服务与运行全量在线基准**：
   - **高并发吞吐优先（Non-MTP + `fp8_e4m3` KV，`4.12M KV tokens`）**：
     ```bash
     docker exec -d qwen4-s5000-gpu4 bash -lc 'ENABLE_MTP=0 KV_CACHE_DTYPE=fp8_e4m3 nohup bash /h/sgl-qwen4-s5000/tools/run52_qwen4_nvfp4_gpu4.sh >/h/probe/qwen4_nohup.out 2>&1'
     ```
   - **低延迟 + 自适应并发兼顾（`NEXTN` MTP + `fp8_e4m3` KV，`3.62M KV tokens`）**：
     ```bash
     docker exec -d qwen4-s5000-gpu4 bash -lc 'ENABLE_MTP=1 KV_CACHE_DTYPE=fp8_e4m3 nohup bash /h/sgl-qwen4-s5000/tools/run52_qwen4_nvfp4_gpu4.sh >/h/probe/qwen4_mtp_nohup.out 2>&1'
     ```
   - **运行在线基准（[bench_qwen4_s5000.py](../tools/bench_qwen4_s5000.py) & [bench_qwen4_s5000_full.py](../tools/bench_qwen4_s5000_full.py)）**：
     ```bash
     docker exec -e PYTHONPATH=/opt/py52:/h/sgl-qwen4-s5000/python qwen4-s5000-gpu4 bash -lc '
       python3.10 -u /h/sgl-qwen4-s5000/tools/bench_qwen4_s5000.py
       python3.10 -u /h/sgl-qwen4-s5000/tools/bench_qwen4_s5000_full.py --needle-12k --mtp-checks --bs 1,2,4,8,16,32,64 --prefill 2048,4096,8192,16384
     '
     ```
