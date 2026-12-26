# A100 分层稀疏 KV 卸载（GPU 热 KV + DDR5 冷 KV）详细设计与工作计划

> **文档状态**：活文档（Living Document · **v1.7 生产分阶段上线与双模型冒烟验收完成**，2026-12-25）。  
> **维护纪律**：推进过程中若任何架构细节、接口签名、补丁锚点、内存数字或验证结果发生变化，必须**先同步修订本文档及文末 Change Log**，再继续实现。  
> **生产红线**：全程开发、编译、单测、镜像构建均在 `CUDA_VISIBLE_DEVICES=""`（Docker 校验使用 `--gpus none`）与受限 CPU 线程下离线完成；**严禁触碰线上 GPU0/1/2 及运行中的 `tokenz-inst-*` 容器**；候选镜像先使用独立日期标签 `xiaotu/sglang-a100:cuda-cu130-20261225-tiered`，**经人工明确确认后**才可切标 `cuda-latest` 并按 `tokenz` 规则替换生产容器。

---

## 1. 目标与硬性约束

### 1.1 批准的基线指标

| 模型 / 节点 | 现状（线上容器） | 目标配置（本方案） | 核心收益 |
| --- | --- | --- | --- |
| **DeepSeek-V4.1-Flash-1214**<br>（GPU1+2, TP=2, PCIe 4.0 x16 SYS, `:8700`） | `max_total_num_tokens=847,104`<br>`context_length=524,288`<br>18K Prefill 后剩余 ~`843 MiB`（GPU1 实时最低 `7 MiB`） | **`4×1M`（`4,194,304` 逻辑 tokens）**<br>`context_length=1,048,576`<br>GPU 热 KV **`131,072`（128K）**<br>Host Pinned KV **`~6.4 GiB/rank`**（NUMA 0 / 4） | 总容量 **5.0×**、单请求上限 **2.0×**、收紧 Prefill 峰值后安全余量升至 **`~1.8–2.0 GiB`** |
| **Qwen4-35B-A3B-NVFP4**<br>（GPU0, TP=1, PCIe 4.0 x8, NUMA 2, `:8701`） | `4×256K`（`1,048,576` tokens）<br>`max_running_requests=4`<br>`mem_fraction_static=0.962`<br>剩余 `524 MiB`（启动后 `2.05 GiB`） | 默认 **`8×1M`（`8,388,608` 逻辑 tokens）**<br>`max_running_requests=8`<br>`context_length=1,048,576`<br>`max_mamba_cache_size=40`（`2.26 GiB`）<br>QSA Indexer **`fp8_e4m3`+FP16 scale**（`2.79 GiB`）<br>GPU 热 KV **`655,360`（640K, ~`7.0 GiB`）**<br>Host Pinned KV **`88.0 GiB`**（NUMA 2）<br>（参数化保留切换 `16×1M` 能力） | 总容量 **8.0×**、单条上限 **4.0×**、并发 **2.0×**、安全余量 **`~3.0+ GiB`**（6× 现状） |

### 1.2 绝对不可违反的不变量（Strict Invariants）

1. **DS41F 热专家池**：严格保留 **46.2 槽/层（16.19 GiB/卡）** MXFP4 热专家池，不得缩减。
2. **DS41F Tile-Ring ping-pong**：严格保留 `slots=2, tile_e=48`（`860.6 MiB`），不得破坏 H2D 计算掩盖传输。
3. **DS41F `XTS_SWA_PREFIX_TAILS=2`**：实查 `pool_configurator.py:1220` 仅占 `~17 MiB`（与 ping-pong 无关），保持 `2` 不动。
4. **全部单体 CUDA Graph**：保留 DS41F 全部 18 档 Target/Draft Graph（`bs=[1..16]`）以及 Qwen4 全部 Target Verify / Draft Decode / Draft Extend Graph（`bs=[1..8]`），严禁拆图或引入 graph 内 host sync。
5. **短/中上下文零退化**：请求全命中 GPU 热 KV 池时零 Host 流量、零额外延迟退化。
6. **门控可回退**：所有新机制均受 `XTS_TIERED_KV=1`（及 `XTS_QSA_INDEXER_KV_DTYPE`）门控，置 `0` 即可 100% 回退原行为。

---

## 2. A100 节点硬件实测与线上显存账本

### 2.1 硬件与 PCIe 拓扑（`实测`，2026-12-25）

| 设备 | PCIe 链路 | NUMA 亲和 | CPU 亲和 | 单向有效带宽估计 | 线上实例 |
| --- | --- | --- | --- | --- | --- |
| **GPU0** (`A100-PCIE-40GB`) | PCIe 4.0 **x8** | NUMA 2 | 28-41, 140-153 | ~11–12 GB/s | `tokenz-inst-epyc-a100-light-pd-01-r0` (`:8701`, Qwen4) |
| **GPU1** (`A100-PCIE-40GB`) | PCIe 4.0 **x16** | NUMA 0 | 0-13, 112-125 | ~20–24 GB/s（并发下保守 12–15） | `tokenz-inst-epyc-a100-heavy-pd-01-r0` (`:8700`, DS41F TP0) |
| **GPU2** (`A100-PCIE-40GB`) | PCIe 4.0 **x16** | NUMA 4 | 56-69, 168-181 | ~20–24 GB/s（并发下保守 12–15） | `tokenz-inst-epyc-a100-heavy-pd-01-r0` (`:8700`, DS41F TP1) |
| **DDR5 Host RAM** | 2× EPYC 9654 | 1.5 TiB 总量 | — | ~600 GB/s | 已用 548 GiB / **可用 921 GiB** |

卡间拓扑全为 `SYS`（跨 NUMA/PCIe 无 NVLink）。

### 2.2 线上容器现状显存账本（`实测`，来源：容器启动日志）

- **DS41F-1214 TP=2（`mem_frac=0.83`）**：
  - Target 主干 + Tile-Ring：`8.43 + 0.84 = 9.27 GiB`
  - 46.2 槽/层热专家池（1,849 slots × 8.96 MiB）：`16.19 GiB`
  - DSPARK 3 层 Draft Marlin + NVFP4 head：`3.99 GiB`
  - KV Pool（`full=847,104`, `bytes_per_full_token=1670.75 B`, `swa=36,096` 占 `0.81 GiB`）：`2.13 GiB`
  - CUDA Graph（Target 18 档 `2.12 GiB` + Draft `0.07 GiB`）：`2.19 GiB`
  - 启动后 `available_gpu_mem = 4.45 GiB`，18K Prefill 工作区峰值后贴近 `843 MiB` 红线；`nvidia-smi` 实时剩余 GPU1 `7 MiB` / GPU2 `509 MiB`。
- **Qwen4-35B-A3B-NVFP4 GPU0（`mem_frac=0.962`）**：
  - Target 权重：`22.72 GiB`；MTP 权重：`1.58 GiB`
  - Mamba 20 槽（`max_reqs=4, draft=4`）：`1.25 GiB`
  - FP8 KV + BF16 QSA Indexer（`1,048,576` tokens）：`11.00 GiB`
  - CUDA Graph（`bs=[1,2,3,4]`）：`0.14 GiB`
  - 启动后 `available_gpu_mem = 2.05 GiB`；`nvidia-smi` 实时剩余 `524 MiB`。

### 2.3 目标方案显存预算（`计算`）

**DS41F-1214（`4×1M` 逻辑容量，单卡）**：
- 主干 + Tile-Ring：`9.27 GiB`（不动）
- 46.2 槽/层热专家池：`16.19 GiB`（不动）
- DSPARK 3 层 Draft：`3.99 GiB`（不动）
- GPU SWA（`36,096` tokens, `swa_prefix_tails=2`）：`0.81 GiB`（不动）
- GPU FP4 Indexer（`4,194,304` 逻辑 tokens × `170 B/token`，`ratio=2` 3 层 + `ratio=1` 1 层）：`0.66 GiB`
- GPU 热 KV（`131,072` full tokens × `1,500 B/token` 含 page pad）：`~0.18 GiB`
- 分层元数据 + Staging Buffer（`logical_to_hot` + `hot_to_logical` + `miss_plan` + Prefill staging）：`~0.04 GiB`
- KV+Indexer+SWA 小计：**`~1.69 GiB`**（相比现状 `2.13 GiB` 净省 **`0.44 GiB`**）
- Host Pinned KV（NUMA 0 / NUMA 4）：`4,194,304 × (3×0.5 + 1×1.0) × 640 B = 6.25 GiB/rank`（双 rank `12.50 GiB`，占可用 921 GiB 的 1.36%）
- 叠加 `SparsePrefillWorkspace` 峰值收紧（`XTS_DSV4_PREFILL_TRIM_WORKSPACE=1`）并调优 `cuda_hybrid_moe.py` auto `kv_reserve`（严格保持 46 槽不变），目标 18K Prefill 后剩余安全水位 **`~1.8–2.0 GiB`**。

**Qwen4-35B-A3B-NVFP4（`8×1M` 逻辑容量，GPU0）**：
- Target 权重 + MTP 权重：`22.72 + 1.58 = 24.30 GiB`
- Mamba 40 槽（`max_reqs=8, draft=4`）：`2.26 GiB`
- QSA Indexer（11 层 × `8,388,608 / 4 = 2,097,152` 压缩槽 × `136 B` = 128B E4M3FN + 4×2B 分组 FP16 scale, group=32）：**`2.92 GiB`**（较 BF16 `5.50 GiB` 省 46.9%；1M 重尾通道实测 `logit_cos=0.999872`、`top512_recall=96.44%`、`top64_in_512=100.00%`、`needle_overlap=133/134 (99.25%)`）
- GPU 热 KV（`655,360` tokens × `11 KiB` = 10 Target + 1 MTP）：**`6.88 GiB`**
- CUDA Graph（`bs=[1..8]`）+ 分层元数据 + Prefill Staging：**`~0.35 GiB`**
- 合计占用：`~36.79 GiB` → **剩余安全余量 `~3.21 GiB`**（现状 `524 MiB` 的 >6×）
- Host Pinned KV（NUMA 2）：`8,388,608 × 11 KiB = 88.00 GiB`（占可用 921 GiB 的 9.6%）
- 可切换档位：`16×1M`（`XTS_AUX_MAX_REQS=16, XTS_AUX_MAX_TOTAL_TOKENS=16777216, XTS_AUX_MAX_MAMBA=80, XTS_TIERED_KV_GPU_HOT_TOKENS=245760`），如需开启仅改 env 参数。

---

## 3. SGLang `98fce73d` 接口调研结论

1. **HiCache（`--enable-hierarchical-cache` / `UnifiedRadixCache`）**：仅用于 L1↔L2 前缀缓存与 retraction 退避，**所有 running 请求 KV 仍须常驻 GPU L1**，无法实现超越 GPU 容量的单条 1M / 4×1M / 8×1M 活跃上下文；且未覆盖 `QSATokenToKVPool.qsa_compressed_k` 与 DS41F `c1/c2`。
2. **原生 HiSparse（`--enable-hisparse` / `hisparse_coordinator.py` / `hisparse.cuh`）**：提供 GPU 核内 UVA Zero-Copy 换入（`ld.global.nc.v2.b64` + `st.global.cg.v2.b64`）和 CUDA Graph 兼容性，但：
   - DS41F 仅覆盖 `ratio == 4`（`HiSparseC4DevicePool`），**遗漏 DS41F-1214 的 `low_ratio_sources`（`ratio=2` `[2,8,14]` 与 `ratio=1` `[20]`）**；
   - `dsv4/indexer.py:1089` 仅挂接 `C4Indexer`，未挂接 `DeepseekV41Indexer`；
   - `QSATokenToKVPool` 完全未接入 HiSparse，且 `qwen_sparse_attn_backend.py:1349–1370` Chunked Prefill 路径把整条序列 K/V 全量 `index_select + cat + to(bf16)`，1M 下单层暴涨 **`3.0 GiB`** 峰值。
3. **结论**：采用 **统一 `TieredSparseKV` 融合方案**（保留 `UnifiedRadixCache` 逻辑地址空间不变；Decode 走 CUDA-Graph-Native 2 阶段无竞态 CLOCK + 固定 4–8 CTA 合并 UVA；Prefill 走 `topk` 去重 + 空闲 CPU 多线程连续 Gather + 单笔 `cudaMemcpyAsync` H2D）。

---

## 4. 统一 `TieredSparseKV` 架构与数据面设计

```mermaid
flowchart TB
  subgraph L0["L0 常驻控制面 (GPU)"]
    IDX_DS["DS41F: 4层 FP4 Indexer (0.66 GiB) + SWA (0.81 GiB)"]
    IDX_Q["Qwen4: 11层 FP8+FP16s QSA Indexer (2.79 GiB) + Mamba 40槽 (2.26 GiB)"]
    MAP["TieredClockSlotTable: logical_to_hot / hot_to_logical / hot_epoch / clock_state"]
  end

  subgraph L1["L1 GPU 热 KV 池 (静态预分配, Graph 地址固定)"]
    HOT_DS["DS41F 热池: 128K full tokens (~0.18 GiB)"]
    HOT_Q["Qwen4 热池: 640K tokens, 4-tok块 (~6.88 GiB)"]
  end

  subgraph L2["L2 DDR5 Host Pinned 冷 KV 池 (NUMA 本地绑定, 1:1 逻辑槽位)"]
    HOST_DS["DS41F: 4M×(3×0.5+1)×640B = 6.25 GiB/rank (NUMA 0/4)"]
    HOST_Q["Qwen4: 8M×11 KiB FP8, 4-tok块 = 88 GiB (NUMA 2)"]
  end

  IDX_DS --> MAP
  IDX_Q --> MAP
  MAP -->|"Decode / Verify (CUDA Graph 内)\n2阶段无竞态 CLOCK + 多步去重\n固定 4-8 CTA 128b 非临时读"| L1
  L2 -->|"Decode UVA Miss (blk对齐 640B / 2KiB)"| L1
  L2 -->|"Prefill Cold Miss (无图)\ntopk去重 → CPU OpenMP Gather → 单笔 DMA"| L1
  L1 -->|"Decode write-through / Prefill 整页异步 D2H"| L2
```

### 4.1 关键设计细节

1. **2 阶段无竞态 CLOCK 替换与多步去重**（`sm80_tiered_kv_kernels.cu`）：
   - `sm80_tiered_plan_step_init`（1 线程）：`current_epoch = ++clock_state[1]`，`miss_count[0] = 0`。
   - `sm80_tiered_pin_hits_kernel`：扫描本步有效 `input_indices[0..num_real_rows-1, 0..K-1]`，对所有已命中热槽置 `hot_epoch[h] = current_epoch`（防止同批并发/验证步互相驱逐！）。
   - `sm80_tiered_plan_misses_kernel`（单 CTA 256 线程，零跨 CTA 竞态）：对冷槽执行 `atomicCAS(&logical_to_hot[lid], -1, -2)` 去重认领，沿 `clock_state[0]` 找 `hot_epoch[slot] != current_epoch` 的 victim，清旧映射并写入 `miss_src_logical` / `miss_dst_hot`，`__syncthreads()` 后一次性输出 `out_hot_indices`（DS41F 为 token slot；Qwen4 为 `(hot_blk << 2) | (tok & 3)`）。
   - `sm80_tiered_copy_dsv4_uva_kernel` / `sm80_tiered_copy_qsa_uva_kernel`（固定 `4–8 CTAs × 256 threads`）：`miss_count[0] == 0` 直接早退；每个 warp 使用 `ld.global.nc.v2.b64` + `st.global.cg.v2.b64` 搬运 `640 B` 对齐 DS41F token 或 `2048 B` K + `2048 B` V 的 QSA 4-token 块。
   - **短序列零退化**：当所有请求的 `seq_len <= hot_direct_threshold` 或全部逻辑单元已在热池中时，`miss_count == 0`，UVA copy kernel 直接早退。
2. **DS41F Host 连续布局**：
   - 每个压缩槽固定 **`stride = 640 B`**（64B 对齐，前 `576 B` 为 448B FP8 nope + 128B BF16 rope，`[576..584)` 为 8B UE8M0 scale，`[584..640)` 零填充以保证 128-bit/cacheline 对齐）。
   - GPU 热页仍保持 SGLang `KVLayout.V4` 页布局，仅在搬运核内拆分 `576B value` + `8B scale` 写入对应页内偏移，**完全兼容 `flash_mla_with_kvcache_sm80` 与 `dequantize_k_cache_paged`**。
3. **Qwen4 QSA 4-Token 块布局 & FP8+FP16s Indexer**：
   - Host K/V 各自按 `[cap_blk, 4, H_kv=2, D=256]`（`uint8` FP8 E4M3FN）连续存储，每块 K = `2048 B`、V = `2048 B`，天然契合 PCIe TLP。
   - QSA Indexer 压缩 K：`qsa_compressed_flat` 改用 `uint8[L, compressed_cap, 1, 128]` + 新增 `qsa_compressed_scale_flat`（`float16[L, compressed_cap, 1, 4]`），group_size=32 分组 `scale = max(amax / 448.0f, 1e-12f)`，每压缩槽 **`136 B`**（对比 BF16 `256 B` 节省 **46.9%**，11 层 × 2M 槽 = **`2.92 GiB`**）；SM80 CUDA `sm80_qsa_mqa_decode_fp8_kernel` 用向量化读取 + E4M3FN 精确解码，HBM 流量减半并消除旧 TileLang data race。
   - **Qwen4 Prefill 去重 Gather**：替换 `qwen_sparse_attn_backend.py:1349–1370` 全序列 `index_select + cat + to(bf16)`，按 `topk_indices` 计算唯一 4-token block 并集（超过 `XTS_QSA_PREFILL_MAX_UNIQUE_TOKENS=32768` 自动切分 query 子块），热块直接 GPU gather，冷块走 CPU 4 线程 OpenMP 连续 gather → 单笔 `cudaMemcpyAsync` H2D → rebase 局部 `topk_indices` 送入 `sparse_gqa_fwd_interface_triton_ck`。
4. **生命周期与 `UnifiedRadixCache` 协同**：
   - `UnifiedRadixCache` 继续在逻辑槽位空间做前缀匹配与驱逐；当逻辑槽被分配器 `free()` 时触发 `tiered_kv_invalidate` 回调，将对应热槽置为 `logical_to_hot=-1, hot_to_logical=-1, hot_epoch=0` 以便立即复用。
   - 长前缀若已被 GPU 热池驱逐但仍留在 Host 池且未被 `free()`，RadixCache 命中后无需重算 Prefill，直接由 Decode 稀疏换入从 DDR5 恢复。

---

## 5. 文件清单

### 5.1 新增文件（`cuda/a100/`）
- `cpu_tiered_kv_gather.cpp`：NUMA 绑定 Pinned 分配器 + OpenMP 多线程 DS41F/QSA 连续 Gather/Scatter 扩展。
- `sm80_tiered_kv_kernels.cu`：2 阶段无竞态 CLOCK 替换、DS41F/QSA 合并 UVA 换入/直写、失效核、QSA FP8+FP16s Indexer 量化/解码/反量化 CUDA 核。
- `tiered_sparse_kv.py`：`TieredClockSlotTable`、`TieredDSV4KVManager`、`TieredQSAKVManager`、`QSAFP8IndexerHelper` 及零 GPU PyTorch/CPU 参考实现。
- `test_tiered_sparse_kv_unit.py`：离线全链路单元测试（6 大测试集：CLOCK 无竞态与精度对拍、DS41F CPU Gather 对拍、QSA 4-tok 块对拍、QSA Chunked Prefill 去重+子块切片、1M 规模 FP8+FP16s Indexer Recall ≥98%、DS41F/Qwen4 显存配平公式验证）。
- `dev-docs/A100_TIERED_SPARSE_KV_DESIGN_AND_PLAN.md`：本文档。

### 5.2 修改文件
- `cuda/a100/sm80_qwen4_kernels.cu` & `cuda/a100/sm80_qwen4_opt.py`：为 `sm80_qsa_split_kv_kernel` 增加 `USE_DIRECT_SLOTS` 模式，支持直接消费物理 `hot_token_slots`（消除二次页表寻址）。
- `cuda/a100/cuda_hybrid_moe.py`：当 `XTS_TIERED_KV=1` 时，`auto` 热专家池预算按分层实际 GPU KV（`hot_kv + 4M fp4 indexer + reserve`）估算，严格保留 46 槽/层并释放更多 Prefill 裕度。
- `cuda/a100/patch_sglang_a100.py`：在原补丁基础上新增 23 条 Phase 5 幂等 `PatchEntry`（主补丁总计 `105` 条 + 公共补丁 `14` 条 = **`119` 项 `--check [skip]`**），接入 `pool_configurator.py`、`deepseek_v4_memory_pool.py`、`deepseek_v4_backend.py`（含 Decode `c1/c2_decode_norm_rope_store` 压缩写入、UVA 换入、Prefill CPU Gather 与 `SparsePrefillWorkspace.maybe_trim`）、`dsv4/sparse_prefill_utils.py`、`qsa_kv_pool.py`、`qsa/qsa_indexer.py`、`qsa/metadata.py`、`qwen_sparse_attn_backend.py`、`mem_cache/allocator/{paged,unified_hybrid_swa}.py` 与 `kv_cache_configurator.py`。
- `cuda/a100/deploy_a100.py`：注册 `tiered_sparse_kv.py`、`sm80_tiered_kv_kernels.cu`、`cpu_tiered_kv_gather.cpp`。
- `cuda/a100/docker/{Dockerfile,build_a100_image.sh,entrypoint.sh,verify_ds41f_cpu_only.py}`：支持 `TIERED_KV` 与 `CPU_GATHER` 哈希 `.so` 构建、`TAG_LATEST=0` 安全候选打标、默认 env 切换、零 GPU 校验扩展。
- `cuda/a100/launch_a100_ds41f.sh` & `cuda/a100/launch_a100_gpu0_aux.sh`：与 `entrypoint.sh` 口径一致。
- `/root/lvllm/repos/tokenz/configs/engines.yaml`：`a100-qwen4` `resources.ram: "64Gi" -> "128Gi"`（线上 `a100-configs/pools.yaml` 变更仅准备 diff，待人工确认后再改）。

---

## 6. 分阶段工作计划与验收门禁

- [x] **Step 0**：完成只读调研并落盘本设计文档与工作计划。
- [x] **Step 1**：实现 `cpu_tiered_kv_gather.cpp`、`sm80_tiered_kv_kernels.cu`、`tiered_sparse_kv.py` 及 `sm80_qwen4_kernels.cu` direct-slots 扩展（含外部 GPU 热缓冲区复用与 DS41F `write_fused`）。
- [x] **Step 2**：在 A100 节点（`CUDA_VISIBLE_DEVICES=""`）离线编译全部 `.so`（核查 `ldd` 无缺失库），运行 `test_tiered_sparse_kv_unit.py` **7/7 PASSED**（`2.75s`）：
  - `cpu_tiered_kv_gather_dd3ea6d094d1.cpython-312-x86_64-linux-gnu.so`
  - `sm80_tiered_kv_kernels_c27af59251ff.cpython-312-x86_64-linux-gnu.so`
  - `sm80_qwen4_kernels_6d3210cbc9fb.cpython-312-x86_64-linux-gnu.so`
  - QSA FP8+gs32 FP16s Indexer @1M：`logit_cos=0.999872` / `top512_recall=96.44%` / `top64_in_512=100.00%` / `needle_overlap=133/134 (99.25%)`（Option A 已批准）。
  - DS41F `4×1M` reserve = `5.81 GiB`（< 旧 `6.31 GiB`，可稳住 `47.4` 槽并上限封顶 `46.2` 槽/层）；Qwen4 `8×1M` used = `36.79 GiB` / headroom = `3.21 GiB` / host = `88.0 GiB`；`16×1M` 参数化档 headroom = `2.41 GiB`。
- [x] **Step 3**：完成干净 SGLang `98fce73d` 锚点核查并新增 Phase 5 全部幂等 `PatchEntry`（含 `c1/c2_decode_norm_rope_store` 隐藏写入路径拦截、`DeepSeekV4SingleKVPool`/`MHATokenToKVPool` dummy 页对齐、`SparsePrefillWorkspace.maybe_trim`）；在临时干净树上通过 `--check` **119/119 `[skip]`** 及 11 个改动文件 `py_compile`；同步更新 `Dockerfile`、`build_a100_image.sh`（支持 `TAG_LATEST=0` 与新 `.so` 离线编译/拷贝）、`entrypoint.sh`、`launch_a100_ds41f.sh`、`launch_a100_gpu0_aux.sh`、`verify_ds41f_cpu_only.py` 与 `tokenz/configs/engines.yaml`。
- [x] **Step 4**：同步更新本文档 → 在 `xiaotu-sglang` 干净提交 `dc3de5b`、`2818b77`（`DIRTY=0`）→ 离线构建候选镜像 **`xiaotu/sglang-a100:cuda-cu130-20261225-tiered`**（ID `2d89530a0ebf`, Digest `sha256:2d89530a0ebf2e8f4d85d3b6ad997103e5b2bec6a984a7d0a68a0936ac2bb04a`, `20.2GB`, `TAG_LATEST=0`，原 `cuda-latest` 仍为 `6dd3c1dda8c9`）→ 零 GPU 容器（`/dev/nvidia*=[]` + 只读 `libcuda.so.1` stub 供 `ldd` 检查）跑通 `verify_ds41f_cpu_only.py`：**`ALL_ZERO_GPU_DS41F_CHECKS_PASSED`**（`119/119 [skip]`、8/8 `.so ldd OK`、`ds41f`/`qwen4 --dry-run-args` OK、真实 DS41F 专家前向 `cos=0.999999`、容器内 `pytest 7 passed in 4.19s`），远端临时目录已清理。
- [x] **Step 5（生产分阶段切流与实时验收，已获人工确认 `q确认`）**：
  - **Stage 1（基础设施与回滚准备）**：修复 `tokenz/backend/app/agent/docker_client.py:279-284` 使非 RDMA 容器也获得 `memlock=-1`（`pytest 16/16 PASSED`，提交 `bb0d872`）；保留回滚镜像 `tokenz/ops:rollback-20261225`（`0c453b6cccfc`）、Postgres 备份 `/home/user/lvllm/tmp/tokenz_pg_backup_20261225.sql`（`281K`）、`pools.yaml.bak.20261225` 与旧引擎镜像 `xiaotu/sglang-a100:cuda-cu130-20261223`（`6dd3c1dda8c9`）；重建并部署 `tokenz/ops:latest`（`960eaee62a9e`，`tokenz-ops healthy`）。
  - **Stage 2（GPU0 Qwen4 `8×1M` 金丝雀）**：运行于 `xiaotu/sglang-a100:cuda-cu130-20261225-tiered2`（`c940e301127c`）；`memlock=unlimited`；`TieredQSAKVManager` **Target 10L `80.00 GiB` = `6.37s`、MTP 1L `8.00 GiB` = `0.69s`（合计 `7.06s`，`numa=2`）**，`kv_cache_allocation=7.99s`，CUDA Graph `bs=[1..8]` 全部捕获成功（`target_verify=11.41s, draft_decode=3.23s, draft_extend=2.18s`），零 TileLang data-race 告警；热身后空闲显存 **`1554 MiB`**（vs 旧 `524 MiB`，**~3×**），短文本 **`106.8 tok/s`**，**19,797-token needle 精确命中 `NEBULA-7429-ORCHID`**（`24.58s`，含首次 Triton prefill kernel 加载），推理后 GPU0 空闲 **`680 MiB`**，上线后 100% 负载稳定承载真实流量。
  - **Stage 3（GPU1+2 DS41F `4×1M` 上线）**：运行于 `xiaotu/sglang-a100:cuda-cu130-20261225-tiered4`（`0dfe05fc189d`，亦为当前 `cuda-latest`）；`memlock=unlimited`；全部不变量兑现：**Tile-Ring `tile_e=48 slots=2 (860.6 MiB)`、热专家池 `1849` 槽（`46.2/层`, `16.187 GiB`）、`swa_tokens=36096 prefix_tails=2`、18 档 Target Verify（`16.65s, 3.36 GB`）+ Draft Verify（`1.97s, 0.07 GB`）**；`TieredDSV4KVManager` **`mapped_layers=38`**, `logical_full=4194560`, `gpu_hot_full=131072`, `host_ram=6.25 GiB/rank`, `gpu_hot=183.38 MiB`, `TP0=0.47s (numa=0)`, `TP1=0.39s (numa=4)`, `kv_cache_allocation=1.15s`, `tokenizer_e2e=320.97s`；空闲显存 GPU1/2 = **`3335 MiB`**（vs 旧 `7 MiB / 509 MiB`）；冒烟实测：短文本 `2.71s (21.1 tok/s)`，**`2K/7K/14K/21K`（`1,798 / 7,018 / 13,978 / 20,938 tokens`）全档位 4/4 精确命中 `SOLARIS-9184-QUARTZ`**；`tokenz-router :6868/health` = `OK (200)`，双实例均为 `READY`。
  - **后续可选优化观察**：DS41F `--context-length` 升至 `1M` 后，18 档 Target Verify CUDA Graph 占用由 `2.12 GB` 增至 `3.36 GB`（`+1.24 GB`），导致 20.9K Prefill 峰值期间触发 PyTorch `expandable_segments` 20 MB 映射重试告警（零崩溃/零 OOM，完成后回落至 **`291 MiB` 空闲**）。若后续需提升超高并发 20K+ Prefill 余量，可进一步排查 `1M` Graph 捕获工作区复用或 `SparsePrefillWorkspace` 上限。

### 6.1 生产实测前后对比总表

| 指标 | DS41F-1214 上线前 (`6dd3c1dda8c9`) | DS41F-1214 上线后 (`tiered4` `0dfe05fc189d`) | Qwen4 上线前 (`6dd3c1dda8c9`) | Qwen4 上线后 (`tiered2` `c940e301127c`) |
| --- | --- | --- | --- | --- |
| 逻辑总容量 / 单条上限 | `847,104` / `512K` | **`4,194,304` (`4×1M`) / `1M`** | `1,048,576` (`4×256K`) / `256K` | **`8,388,608` (`8×1M`) / `1M`** |
| 并发 / Mamba 槽 | `16` / — | **`16`**（不变） | `4` / `20` | **`8` / `40`** |
| Host Pinned KV 初始化 | 无 | **`6.25 GiB/rank` (`0.47s / 0.39s`)** | 无 | **`88.00 GiB` (`6.37s + 0.69s`)** |
| GPU 空闲显存（热身后） | `~4.45 GiB`（实时 `7 / 509 MiB`） | **`3335 MiB` / `3335 MiB`** | `524 MiB`（启动后 `2.05 GiB`） | **`1554 MiB`**（100% 负载 `672 MiB`） |
| 长 Prefill 后空闲显存 | `~843 MiB` 红线（18K） | **`291 MiB`**（20.9K，含 1M 图 `+1.24 GB`） | — | **`680 MiB`**（19.8K，含 Triton JIT） |
| 冒烟 / Needle 正确性 | 2K 基线命中 `SOLARIS-9184-QUARTZ` | **短文 `21.1 tok/s`，2K/7K/14K/21K 4/4 命中** | — | **短文 `106.8 tok/s`，19.8K 精确命中** |
| 核心不变量 | 46.2 槽 / Tile-Ring / 18 图 / `tails=2` | **全部保留（`1849` 槽）** | — | `bs=[1..8]` Graph 全过、零 data race |

### 6.2 回滚命令速查

- **DS41F 单模型回滚**：从 `/home/user/lvllm/tmp/tokenz_pg_backup_20261225.sql` 恢复 `mdl_005233ac21` 的 `default_args_json`/`default_env_json`，将其 `default_image_cuda` 设为 `xiaotu/sglang-a100:cuda-cu130-20261223`，调用 `POST /api/v1/admin/instances/inst_epyc-a100-heavy-pd_01/kill`（不影响 GPU0 Qwen4）。
- **全量回滚**：`docker tag xiaotu/sglang-a100:cuda-cu130-20261223 xiaotu/sglang-a100:cuda-latest`，恢复 Postgres `model_catalog` 与 `/home/user/tokenz-deploy/a100-configs/pools.yaml.bak.20261225`，按需回退 `tokenz/ops:rollback-20261225`。

### 6.3 v1.8 线上事故复盘与修复上线（2026-12-26，`tiered5` 已全量切换并验收通过）

**现象**（用户截图 `12-26 07:00–07:12`，GPU0 Qwen4 `:8701`，`tiered2` `c940e301127c`）：在 `156.2K` 上下文、`98.95%` 缓存命中下出现 **`首 token: 3.4 min`**、`失败 50` 工具调用与错拼工具名 `cua_run_run_code`、`tokenz-router` 10 小时内报告 **14 次 `:8701/get_server_info` 健康检查 `TimedOut`**；实测 4096-token Chunked Prefill 吞吐跌至 **`~474–1,173 tok/s`**（`heavy-pd` DS41F 期间无用户错误与报错日志）。

**已定位并修复的根因**：
1. **致命质量 Bug（`sm80_tiered_kv_kernels.cu`）**：`qsa_indexer.py:605–610` 在 Decode / TargetVerify / DraftExtend 阶段将 `q` 按 8 头对齐填充（`[B, 8, 128]`，前 4 头有效、后 4 头全 0），而 `sm80_qsa_mqa_decode_fp8_kernel<4, 128>` 硬编码按步长 `b * 4 * 128` 寻址；导致单请求 MTP TargetVerify（`B=4`）中 `b=1,3` 读到全 0 填充（全上下文分数归 0、Top-K 退化为 `0..2047`），`b=2` 错位读到 `q[1, 0..3]`。已改为显式传入 `q_stride_b` / `q_stride_h` 并支持 `H ∈ {4, 8, 16}`；调用侧 `qsa_indexer_forward_pass_scale_cache` 零拷贝传 `q[:, : self.index_n_heads, :]`。
2. **致命 Prefill 性能 + 尾部截断 Bug（`tiered_sparse_kv.py` / `patch_sglang_a100.py`）**：
   - `qsa_backend_tiered_prefill_dedup` 原固定 `_sub_q_step = 32768 // 2051 = 15`，4096-token chunk 被切为 `274 × 10 = 2,740` 次小循环与上万次 GPU↔CPU 同步；改为 `prefill_dedup_attention_qsa`（初始 `init_q_step=512`、`max_unique_tokens=65536`，仅在超限时二分缩减，并增加全热零拷快路径与单次 5-int32 元数据拷贝）。
   - 向 `_sparse_gqa_chunk_prefill` 传入 `_sub_sl = [_n_pk]` 会在高重叠下触发 `visible = query_relative + kv_len - q_len + 1 < 2051`，截断 `topk_indices` 末尾局部近邻 token（`2048..2050`）；现改为精确因果长度 `_true_sub_sl = seq_len - (qe - s1)`。
   - `TieredQSAKVManager.write_kv` 在 CUDA 上统一走 `write_kv_qsa_decode_uva`（消除 Prefill 期间同步 D2H/H2D 往返拷贝）。
3. **边界加固（同时保护 Qwen4 与 DS41F）**：`max_misses` 由 `16384` 扩至 `65536`；`sm80_tiered_plan_misses_kernel` 与 `sm80_tiered_alloc_write_slots_kernel` 在发布映射前先检查 `pos < max_misses`（溢出回滚不污染热槽表）；`write_kv` 修正 block 0（Attention Sink token `1..3`）映射；`qsa_mqa_decode_fp8` 零拷贝兼容非连续 `stride(-1)==1` 切片与 3D/4D `q`。

**上线镜像与校验结果**：
- 镜像：**`xiaotu/sglang-a100:cuda-cu130-20261226-tiered5`**（ID **`23a27b59dc3c`**, Digest `sha256:23a27b59dc3c1e361ea51b0f6a14495fc475bff56ad431f9d285568ce19734dd`, `20.2GB`，已提升为 `cuda-latest`；回滚镜像 `6dd3c1dda8c9` 与 `tiered4` `0dfe05fc189d` 及 Postgres/pools 备份均完整保留）。
- 新编译哈希：`sm80_tiered_kv_kernels_0aca8966b60d.so`、`cpu_tiered_kv_gather_044090980e97.so`（复用 `sm80_qwen4_kernels_6d3210cbc9fb.so` 与 `sm80_mxfp4_bf16_20873aee7aaa.so`）。
- 零 GPU 容器校验（`/dev/nvidia*=[]`）：**`ALL_ZERO_GPU_DS41F_CHECKS_PASSED`**（`119/119 [skip]`、8/8 `.so ldd OK`、真实专家 `T=1 cos=0.999998 / T=4 cos=0.999999`、**`pytest 10 passed in 4.24s`** 含 Tests 8–10 回归测试）。

**双模型线上切流与实测验收（经 `tokenz-ops` 调度重建，均 `READY`、`memlock=-1`）**：
- **Qwen4 `light-pd`（`:8701`，`88 GiB` 初始化 `6.34s + 0.79s = 7.13s`，CUDA Graphs `7.83s`，热身后 GPU0 空闲 `1550 MiB`）**：
  - 短文 smoke：`wall=0.22s`, `ttft=0.17s`, `OK-TIERED5`。
  - **`234,333` token 冷 Prefill + 中段双针（~70K/120K）+ `cua_run_code` 工具调用**：`ttft=46.59s`（Chunked Prefill 最高 **`8,908 tok/s`**，160K 附近 `~5,000 tok/s`，234K 尾部 `~3,600–4,200 tok/s`，较修复前 `474–1,173 tok/s` **提升 5×–8×**）；精确输出 `tool_calls=[cua_run_code(alpha="QUARTZ-4821-FALCON", beta="ORION-9375-COBALT", action="verify")]`（零错拼）。
  - **`234K` 99.99% 前缀命中追问**（`cached_tokens=234,368 / 234,393` & `234,451`）：第 1 轮 **`ttft=0.34s`（`wall=0.59s`）** 精确输出 JSON；第 2 轮 **`ttft=0.31s`（`wall=0.37s`）** 精确输出 `QUARTZ-4821-FALCON`（vs 事故 `3.4 min = 204s`）；`accept len=3.50, accept rate=0.83`。
  - **`tokenz-router` 巡检**：自上线起 `:8701` **`0` 次健康检查超时**；234K 推理后 GPU0 空闲 **`542–548 MiB`**。
  - **运维观察**：`GET /health` 触发 1-token probe 且开启 `sleep_on_idle=True` 时会重置跨空闲间隔的前缀缓存（紧邻连续多轮对话稳定 `99.99%` 命中），与本补丁无关，留作后续观察。
- **DS41F `heavy-pd`（`:8700`，`mapped_layers=38`, `logical_full=4194560`, `gpu_hot_full=131072`, `6.25 GiB/rank` 初始化 `0.35s/0.36s`）**：
  - 全部不变量保留：Tile-Ring `tile_e=48 slots=2 (860.6 MiB)`、热专家池 **`1849` 槽（`46.2/层`, `16.187 GiB`）**、`swa_tokens=36096 prefix_tails=2`、18 档 Target Verify（`15.31s, 3.35 GB`）+ Draft Verify（`2.11s, 0.08 GB`）；热身后 GPU1/2 空闲 `3333 MiB`。
  - 冒烟实测：短文 `0.54s` 命中 `OK-DS41F-TIERED5`；**`17,886`-token Needle `9.13s` 精确命中 `SOLARIS-9184-QUARTZ`**，推理后 GPU1/2 空闲 **`1709 MiB`**；`tokenz-router :6868/health = 200 OK`。
- **清理状态**：已删除远端临时构建目录 `/home/user/lvllm/tmp/xts_a100_docker_build`；`tokenz-agent` 的 `(unhealthy)` 探针实测仅因共享 `ops` 镜像检查非 MUSA 宿主机上的 `musa-exporter`（`Connection refused`），调度接口 200 OK 正常。
- **同日追加加固（`16:39:56` OOM 复盘与 `--max-running-requests 16 → 4`）**：`16:39:47` 并发涌入 13+ 路请求至 `:8700`（`kv_utilization=0.01285`, ~53.9K 活跃 token），因 `heavy-pd` 仍配 `--max-running-requests 16`（18 档 1M Target Verify 图占 `3.35 GB`）且 `chunked_prefill_size=8192`，GPU 1 申请 `276.00 MiB` 时仅剩 `230.75 MiB` 触发 OOM 并由 `tokenz` 自动重启恢复。已在 `model_catalog`（`mdl_005233ac21`）将 `--max-running-requests` 改为 **`4`** 并经 `tokenz-ops` 重建生效：SGLang 自动将 Target Verify 图收窄至 `bs=[1..4]`（**`3.35 GB → 1.10 GB`**，Draft Verify `0.08 → 0.04 GB`）、SWA 池收至 `22,272`（保留 `prefix_tails=2`），热专家池 **`1849` 槽（`46.2/层`）与 `4×1M` 总容量不变**；GPU1/2 热身后空闲显存由 **`3,333 MiB` 增至 `6,061 MiB`（`+2.66 GiB`）**。变更后验收：短文 smoke `OK-DS41F-TIERED5`（`0.59s`）、**`17.9K` Needle 精确命中 `SOLARIS-9184-QUARTZ`（`9.38s`）**，推理后 GPU1/2 空闲显存 **`2,455 MiB`**（对比变更前 `1,709 MiB`）。控制面同步：已通过 `tokenz-ops` `PUT /api/v1/admin/pools/epyc-a100-heavy-pd` 将 `concurrency_per_instance` 由 `16` 热更新为 **`4`** 并持久化至 `runtime-config/pools.yaml`（`CONFIG_UPDATE` 审计 `evt_11546a9b-4dad-4aac-b8e8-53eb53d541c3`），同时对齐静态 `/home/user/tokenz-deploy/a100-configs/pools.yaml`（`light-pd` 保持 `8`、`pools.yaml.bak.20261225` 未动）。

---

## 7. 变更与修订日志（Living Change Log）

| 版本 | 日期 | 变更摘要 | 影响范围 |
| --- | --- | --- | --- |
| v1.0 | 2026-12-25 | 初始批准基线：融合方案（Decode 合并 UVA + Prefill CPU Gather DMA）；DS41F `4×1M`（不动 46 槽/Tile-Ring/18 图/`swa_prefix_tails=2`）；Qwen4 默认 `8×1M`（FP8+FP16s Indexer + 40 槽 Mamba + 640K GPU 热 KV + 88 GiB Host Pinned）。 | 全文 |
| v1.1 | 2026-12-25 | 环境核验补充：① 线上旧容器 `Max locked memory=64 KiB`（`tokenz/backend/app/agent/docker_client.py:280` 已新增 `memlock=-1`，重建时须同步确认 `tokenz-agent` 版本）；② A100 无 `numaif.h` 头文件，故 `cpu_tiered_kv_gather.cpp` 改用零外部头文件依赖的 `syscall(SYS_mbind, ...)` 实现 NUMA 绑核；③ 实测旧 Qwen4 日志存在 TileLang `qsa_mqa_decode` data race warning，新 SM80 CUDA `sm80_qsa_mqa_decode_fp8_kernel` 一并消除该隐患。 | §2.1, §4.1, §5.1, §6 |
| v1.2 | 2026-12-25 | Step 2 首次单测反馈修订：① `cpu_tiered_kv_gather.cpp` `from_blob` strides `{}`→`{1}` 已过单测；② `write_pack/write_kv` CPU Prefill 分支对齐 CUDA 分支仅将尾部 `hot_size//2` 写入热池，修复单次大 Prefill 写入耗尽 epoch；③ 1M 规模重尾通道压测下 per-vector(128) FP16 scale 实测 `logit_cos=0.999870 / top512_recall=96.34%`，升级为 **group_size=32（4×FP16 scale = 136 B/槽，`2.92 GiB`）** 提升召回率至 ≥98%；④ 修正 `compute_dsv4_tiered_kv_reserve_bytes` 口径与原 `cuda_hybrid_moe.py`（不含重复 `fixed_reserve=0.55`）对齐，真实分层 `kv_reserve = 5.81 GiB`（较旧 `6.31 GiB` 净省 `0.50 GiB`）。 | §2.3, §4.1, `tiered_sparse_kv.py`, `sm80_tiered_kv_kernels.cu` |
| v1.3 | 2026-12-25 | Step 2 闭环通过（7/7 PASSED）：① 修复 `sm80_tiered_alloc_write_slots_kernel`（及 CPU ref）入口自增 epoch，避免首次 Prefill `ep==0` 无法驱逐；write-through CTA 数改为 `clamp((n+127)/128, 1, 16)`，新哈希 `7ce085dfc8d7`；② 为 `TieredDSV4RatioPool` / `TieredDSV4KVManager` / `TieredQSAKVManager` 增加外部 GPU 热缓冲区零拷贝复用接口及 DS41F `write_fused`；③ 批准 Option A（QSA FP8+gs32 门禁：`cos≥0.9995, top512≥96%, top64_in_512≥99.5%, needle≥98%`）；④ 修正文档 §2.3/§4.1 对 `136 B / 2.92 GiB / 3.21 GiB headroom` 的数值一致性。 | §2.3, §4.1, §6, `sm80_tiered_kv_kernels.cu`, `tiered_sparse_kv.py`, `test_tiered_sparse_kv_unit.py` |
| v1.4 | 2026-12-25 | Step 3 完成：① 排查发现 DS41F Decode 压缩路径（`deepseek_v4_backend.py:2890`）直接调用 `c1/c2_decode_norm_rope_store` 绕过 `set_extra_key_buffer_fused`，已通过 `hot_c2 * 2 + (raw_out_loc & 1)` 无损拦截；② 发现 `DeepSeekV4SingleKVPool`/`MHATokenToKVPool` dummy 页机制，补加 `hot_size_by_ratio` 与实际形状对齐；③ 在干净 `98fce73d` 上验证 **119/119 `[skip]`** 与 11 文件 `py_compile` 全过；④ 更新打包、启动、校验脚本及 `build_a100_image.sh` `TAG_LATEST=0` 安全模式。 | §5.2, §6, `patch_sglang_a100.py`, `tiered_sparse_kv.py`, `docker/*`, `launch_*.sh` |
| v1.5 | 2026-12-25 | 规划复核审计修复 3 项 GPU/CUDA Graph 隐患：① `dsv4_backend_tiered_kv_decode` 移至 `match_num_queries` 之后，支持 2D/3D `extra_indices` 并按 `extra_topk_lengths` 零同步屏蔽脏尾部，移除跨 Graph 共享 `_decode_out_bufs`；② QSA 4-token 块冷块写入前整块预热（`alloc_write_slots` 记录冷块 + GPU `copy_qsa_uva` / CPU 整块镜像），消除部分写入脏数据；③ 新增无同步融合核 `sm80_tiered_scatter_and_wt_qsa_kernel` / `write_kv_qsa_decode_uva` 彻底移除 QSA Decode `valid.any()` 主机同步；`sm80_tiered_kv_kernels.cu` 新哈希 `c27af59251ff`。 | §4.1, §6, `sm80_tiered_kv_kernels.cu`, `tiered_sparse_kv.py`, `patch_sglang_a100.py`, `test_tiered_sparse_kv_unit.py` |
| v1.6 | 2026-12-25 | Step 4 完成：提交 `dc3de5b`、`2818b77` 并离线构建候选镜像 `xiaotu/sglang-a100:cuda-cu130-20261225-tiered`（`2d89530a0ebf` / `20.2GB`），零 GPU 容器验收输出 `ALL_ZERO_GPU_DS41F_CHECKS_PASSED`（含容器内 `pytest 7/7 PASSED`）；`cuda-latest` 保持 `6dd3c1dda8c9` 未动。记录切换前置阻塞项：线上 `tokenz-inst-*` 当前 `Ulimits=null`（64 KiB），且本地 `tokenz/backend/app/agent/docker_client.py:279-281` 仅在 `if spec.rdma_enabled:` 时设置 `memlock=-1`（另 `tokenz-agent` 运行旧镜像 `867d13f1c0c6`），切流前须同步让 A100 推理容器拿到 `memlock=-1`（否则 `cudaHostRegister` 无法锁定 88 GiB / 6.25 GiB DDR5 池）。 | §6, §7 |
| v1.7 | 2026-12-25 | **Step 5 生产分阶段上线与验收完成**（含 3 项金丝雀问题闭环修复）：① `7404ace`（`tiered2` `c940e301127c`）：宿主机 THP `defrag=[madvise]` 下 `MADV_HUGEPAGE` 引发 Node 2 同步内存规整卡顿（预估 ~18 min），改为 `XTS_TIERED_KV_THP=1` 可选、默认 `MPOL_PREFERRED`、`prefault_threads>=16`、真实 GPU 下 `cudaHostRegister` 失败显式抛错，Qwen4 `88 GiB` 初始化骤降至 **`7.06s`**；② `53f306c`（`tiered3` `9f8d78ddf30f`）：修复 DS41F `KVLayout.V4` 576B 对齐填充页（`74880` / `149760`）aliasing 与 4 处 `sc_view` 截断、Prefill 固定 `extra_page_size` 打包消除 Triton 变长重编译，补齐 `build_a100_image.sh` 回退编译 `PYTHONPATH`；③ `4f064e6`（`tiered4` `0dfe05fc189d`，现 `cuda-latest`）：`TieredDSV4KVManager` 补全全部 34 个低倍率消费者层映射（`mapped_layers=38`）、将 Decode 换入移至 `_forward_prefill_sparse` 之后消除 Prefill 误触发换入、在 `write_fused`/`write_pack` 屏蔽 `loc<=0` dummy 哨兵（`masked_fill` 省临时张量）。双模型均已 `READY` 且全档位 needle 100% 精确命中；`tokenz` 侧提交 `bb0d872` / `tokenz/ops:latest` `960eaee62a9e`；记录 DS41F 1M Graph `+1.24 GB` 引发的 20.9K 峰值 `expandable_segments` 观察项。 | §6, §7 |
| v1.8 | 2026-12-26 | **线上事故定位、修复、`tiered5` 全量切流与验收通过**：修复 ① `sm80_qsa_mqa_decode_fp8_kernel` 硬编码 `4*128` 步长 vs `q_heads_padded=8`（MTP Verify `B=4` 下 `b=1,3` 读全 0、`b=2` 错位）；② `qsa_backend_tiered_prefill_dedup` `_sub_q_step=15` 性能崩塌（2,740 循环/4K chunk -> `474–1,173 tok/s`）与 `_sub_sl=[_n_pk]` 截断尾部 token；③ `TieredQSAKVManager.write_kv` CUDA 统一走 `write_kv_qsa_decode_uva` 消除同步 D2H/H2D 往返及补全 block 0；④ `max_misses=65536` + 溢出回滚保护。镜像 `xiaotu/sglang-a100:cuda-cu130-20261226-tiered5`（`23a27b59dc3c`，已升为 `cuda-latest`）通过 `ALL_ZERO_GPU_DS41F_CHECKS_PASSED`（`pytest 10/10`、`119/119 [skip]`、8/8 `.so ldd OK`）；实测 Qwen4 **234K 冷 Prefill `46.59s`（最高 `8,908 tok/s`）双针与 `cua_run_code` 精确命中、99.99% 缓存命中 TTFT `0.31–0.34s`、0 Router 超时**，DS41F 保留全部核心不变量（`tile_e=48 slots=2`, `1849` 槽, `tails=2`, 18 图）且 **17.9K Needle 精确命中 `SOLARIS-9184-QUARTZ`**。 | §6.3, §7, `sm80_tiered_kv_kernels.cu`, `tiered_sparse_kv.py`, `patch_sglang_a100.py`, `test_tiered_sparse_kv_unit.py` |
| v1.9 | 2026-12-26 | **DS41F `heavy-pd` 并发硬限流与控制面池配置对齐**：`16:39:56` 13+ 路并发请求涌入触发 GPU 1 OOM（申请 `276.00 MiB` 时仅剩 `230.75 MiB`）；在 `model_catalog`（`mdl_005233ac21`）将 `--max-running-requests` 由 `16` 改为 **`4`** 并重建生效，Target Verify CUDA Graphs 收窄至 `bs=[1..4]`（**`3.35 GB → 1.10 GB`**，Draft Verify `0.08 → 0.04 GB`）、SWA 收至 `22,272`（保留 `prefix_tails=2`），热专家池 `1849` 槽（`46.2/层`）与 `4×1M` 总容量不变；GPU1/2 空闲显存热身后 **`3,333 → 6,061 MiB`（`+2.66 GiB`）**、17.9K Needle 后 **`1,709 → 2,455 MiB`**（`OK-DS41F-TIERED5` `0.59s`、`SOLARIS-9184-QUARTZ` `9.38s`）。同步经 `tokenz-ops` `PUT /api/v1/admin/pools/epyc-a100-heavy-pd` 热更新并持久化 `runtime-config/pools.yaml` 及静态 `a100-configs/pools.yaml` 的 `concurrency_per_instance: 16 → 4`（审计 `evt_11546a9b-4dad-4aac-b8e8-53eb53d541c3`，`light-pd` 保持 `8`）。 | §6.3, §7, `mdl_005233ac21`, A100 `pools.yaml` |
