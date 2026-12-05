# Route A Phase 3 实施报告：M1000 NVFP4 4 KiB 对齐预测式 NVMe 专家分页

> 分支：`feat/route-a`（基于 `v0.2.0` `08d099c` + Phase 0/1/2 提交）  
> 目标设备：Moore Threads M1000（`lf-aibook`，`AB100` `mp_22`，30.06 GiB 统一内存，`integrated=1`，`pageableMemoryAccess=0`，12 核 `aarch64` Cortex-A78 + `Lexar SSD NM7A1 1TB` NVMe）  
> 测试模型：`/home/lf/models/Qwen4-35B-A3B-NVFP4`（43.643 GiB，40 层 × 256 专家，`top_k=8`，`H=2048`，`I=512`，`group_size=16`，原始权重目录严格只读）  
> 隔离约束：**未触碰 S5000 GPU 0–3 在线服务与 A100 服务器**

---

## 1. 背景与 M1000 `O_DIRECT` 实测硬件发现 `[实测]` `[源码]`

1. **统一内存约束**：`Qwen4-35B-A3B-NVFP4` 全量权重 `43.643 GiB`（其中 PLE `19.07 GiB` + 40 层路由专家 `16.875 GiB` + 稠密/GDN/Attn/Shared 等 `~7.7 GiB`），大于 M1000 主机可用的 `~27 GiB` 统一内存；在此前已完成 `safetensors` 零拷 mmap PLE（RSS 仅 `+3.7 MiB`）基础上，Phase 3 将占 `16.875 GiB` 的路由专家改为受控槽位缓存 + NVMe 按需/预测换页。
2. **M1000 Kernel `7.0.14` I/O 实测对比**：在 `lf-aibook` 上直接以 `model-00006-of-00011.safetensors` 为样本测得单专家 4 KiB 块（`1,773,568 B = 1,732 KiB`）：

| 传输路径 | 实测耗时/带宽 | 结论 |
|---|---:|---|
| `os.O_DIRECT` 直读入 `musaHostAllocMapped` 或 `torch pin_memory` | **`EFAULT (Errno 14)`** `[实测]` | 内核 DMA 不支持直接写入 MUSA mapped / pinned 虚拟页 |
| `os.preadv`（普通缓冲 + `POSIX_FADV_DONTNEED`）-> mapped | `2.178 ms/expert`（`0.76 GiB/s`） `[实测]` | 内核 page cache 拷贝路径偏慢 |
| `O_DIRECT` 单线程 -> 页对齐 `mmap(-1, stride)` 中转缓冲区 | `0.617 ms/expert`（`2.68 GiB/s`） `[实测]` | 绕过 OS page cache，延迟降 `3.5×` |
| **4 线程并发 `O_DIRECT` -> 复用 `mmap` 中转 + `ctypes.memmove` -> `musaHostAllocMapped`** | `0.457 ms/expert`（**`3.62 GiB/s`** I/O）+ `0.264 ms/expert`（**`6.26 GiB/s`** 内存拷贝） `[实测]` | 采用**每工作线程持久化复用页对齐 `mmap` 缓冲区 + 零拷贝 `musaHostAllocMapped` 槽位池**架构 |

---

## 2. 核心架构与组件说明 `[源码]`

### 2.1 `XTN4` v1 4 KiB 对齐打包器（[`m1000/pack_nvfp4_extents.py`](../m1000/pack_nvfp4_extents.py)）
- 原始 FP4 与 scale 张量天然全部为 64 KiB 整数倍，单专家连续二进制记录布局（总对齐步长 **`1,773,568 B` = `1,732 KiB` = `433 × 4096 B`**）：
  - `w13`（`gate+up` `[1024, 1024] uint8`）：`1,048,576 B`（offset `0`）
  - `w2`（`down` `[2048, 256] uint8`）：`524,288 B`（offset `1,048,576`）
  - `s13`（`[1024, 128] uint8`，源自 `F8_E4M3` 视图）：`131,072 B`（offset `1,572,864`）
  - `s2`（`[2048, 32] uint8`）：`65,536 B`（offset `1,703,936`）
  - `gs13`（`[gs_gate, gs_up] 2×f32` = `8 B`）+ `gs2`（`gs_down f32` = `4 B`）+ `4,084 B` 零填充 -> 对齐至 `1,773,568 B`。
- 全 40 层 × 256 专家打包至 `/home/lf/models/Qwen4-35B-A3B-NVFP4-extents`：
  - 总耗时 **`58.56 s`**（单层 `433.0 MiB` 约 `1.0–1.4 s`），磁盘占用 **`17 GiB`**（`16.914 GiB`），打包结束后通过 `POSIX_FADV_DONTNEED` 释放 OS 缓存（系统可用内存保持 `27 GiB`）[实测]。
  - 32 组随机跨层/跨专家采样回读比对原 `safetensors`：**`32/32` 零字节差异（`0-byte diff`）** [实测]。

### 2.2 `DirectExtentReader`、`MappedSlotBank` 与预测预取（[`m1000/nvfp4_expert_pager.py`](../m1000/nvfp4_expert_pager.py)）
- **共享 4 线程 `O_DIRECT` 读取器（`DirectExtentReader`）**：全局复用 `4` 个页对齐 `mmap` 缓冲区（总计 `~6.77 MiB`），在不支持 `O_DIRECT` 的文件系统（如 unit test 中的 `tmpfs`）自动降级为 `os.O_RDONLY` + `POSIX_FADV_DONTNEED`。
- **受控零拷贝槽位池（`MappedSlotBank`）**：每层分配单一连续 `musaHostAllocMapped`（`host_ptr == dev_ptr`，16B/4K 对齐）张量视图，将每层专家从 `256` 压缩到 `S`（默认 `64`）：`S=64` 时 40 层总槽位池占用 `~4.22 GiB`（节省 **`12.66 GiB`** 常驻内存）[源码]。
- **LRU 替换 + GPU Event 栅栏 + 无额外权重前瞻预取**：
  - 正常命中零 GPU 流同步；仅在淘汰旧槽位覆盖前对本层 `torch.musa.Event` 执行一次 `synchronize()`；
  - `decode (M <= 16)` 若触发唯一专家数 `<= num_slots` 直接通过 `musa_nvfp4_moe_forward` 以物理 `slot_ids` 零拷贝执行，若稀疏激活超槽位或 `prefill (M > 16)` 自动走命中优先 + 分批并行换页回退路径；
  - 在 `qwen4_exp.py:_run_ffn_stage` 中 `ffn_boundary.prepare` 之后利用下一层已常驻的轻量线性门控 `next_mlp.gate(hidden_states)` 做零额外权重预测，仅当下一层 `Event.query()` 空闲时通过 `prefetch_async` 提交后台 `O_DIRECT` 预取。

### 2.3 Opt-in 门控与 Overlay 接入（[`m1000/build_overlay.py`](../m1000/build_overlay.py)、[`m1000/launch_qwen4_nvfp4.sh`](../m1000/launch_qwen4_nvfp4.sh)）
- 仅在 `XIAOTU_EXPERT_PAGING=1`（默认 **`"0"`**）时生效：
  - `weight_utils.py:safetensors_weights_iterator` 与 `qwen4_exp.py:load_weights` 直接跳过 `".mlp.experts."`（跳过 122,882 个专家张量 / `16.9 GiB` 启动加载）；
  - `modelopt_quant.py` 注册轻量化占位参数并绑定 `_nvfp4_paged_cache`，在 `is_in_breakable_cuda_graph()` 时通过 `eager_on_graph` 保护分段图捕获。

---

## 3. 单元测试与端到端 40 层实测结果 `[实测]`

### 3.1 M1000 真机与本地单元测试
- **本地 CPU 单元测试与回归**（`python3 -m unittest -v tests/test_phase3_nvfp4_pager.py tests/test_phase2_mailbox_and_planner.py tests/test_sticky_router_and_numa.py`）：**`16/16 PASS`**（`2.517s`）[实测]。
- **M1000真机全套单元测试**（`python3 /home/lf/xiaotu-sglang/m1000/test_m1000_units.py`，Overlay 编译校验 `141` 文件 `OK`）：**`ALL_UNIT_TESTS_PASSED`（5/5 通过）** [实测]，其中 Test 5（`L0 S=16 << 256`、`mapped bank = 27.00 MiB`、`RSS Δ = 0.0 MiB`）：
  - `Paged MoE M=1 (pool=8/16)`：`cos=(0.999999, 0.999999)`，`rel=(0.00195, 0.00276)`；
  - `Paged MoE M=4 (pool=14/16)`：`cos=(1.000001, 1.000000)`，`rel=(0.00142, 0.00271)`；
  - `Paged MoE M=32 (pool=48/16)`（跨槽位淘汰+分批重载）：`cos=(0.999984, 0.999981)`，`rel=(0.00823, 0.00515)`，`evictions=68`；
  - 预测预取验证：`prefetch_submitted=4 -> prefetch_hits=4`（0 额外按需 miss）；
  - `MUSAGraph` 映射槽位池捕获 + 双输入 replay：`g_err1=0.0`，`differ=True`。

### 3.2 M1000 `Qwen4-35B-A3B-NVFP4` 全 40 层 E2E 服务实测（`32K` 上下文）
启动参数：`XIAOTU_EXPERT_PAGING=1 XIAOTU_EXPERT_SLOTS=64 XIAOTU_EXPERT_PREFETCH=1` + `m1000/launch_qwen4_nvfp4.sh`（`--context-length 32768 --max-total-tokens 32768 --mem-fraction-static 0.90 --disable-cuda-graph --language-model-only --ple-offload-backend safetensors`）：

| 实测指标 | Phase 3 实测结果 | 备注 |
|---|---|---|
| 权重加载耗时（`load_weight`） | **`12.02 s`** | 跳过 `16.9 GiB` 专家加载；11 shard 读取 `~5s` |
| 模型与槽位池内存占用（`mem_usage`） | **`12.16 GB`** | 启动前可用 `24.47 GB`，加载后剩余 `12.32 GB` |
| 上下文与 KV 容量 | **`context_len=32768`**, **`max_total_num_tokens=32768`** | 相对基线 `4096` 提升 **`8×`**，KV 分后仍留 `avail=11.03 GB` |
| 系统 `free -m`（推理后） | `used=21,625 MiB`，**`available=9,156 MiB`** | `scheduler RSS=6.04 GiB`，`parent RSS=1.69 GiB`，`detokenizer RSS=1.59 GiB` |
| Swap 变化（`SwapUsed`） | **`760 MiB -> 760 MiB`（`Swap Δ = 0 MiB`）** | 零 Swap 抖动，测试完毕已洁净退出 |
| 请求 1（中文数学逻辑，64 chunks） | 正确推理输出 `w=5, l=7, Area=35 cm²` | `TTFT=12.14s`，`decode=2.38 tok/s` |
| 请求 2（两段英文技术摘要，64 chunks） | 准确提取 3 点技术要点 | `TTFT=13.46s`，`decode=2.27 tok/s`；log 记录暖 prefill `5.20 tok/s`、decode `2.29 tok/s` |

> `[推断]` 由于推理期系统仍有 **`9,156 MiB`（~8.94 GiB）空闲可用内存**且 `Swap Δ = 0`，后续如需进一步提升 LRU 命中率并压低冷换页延迟，可将 `XIAOTU_EXPERT_SLOTS` 调高至 `96`（增加 `~2.11 GiB`）或 `128`（增加 `~4.22 GiB`）。

---

## 4. 默认开启采纳与零传参复测验证 `[实测]` `[源码]`

经上述 E2E 与单元测试验证通过后，已在 [`m1000/launch_qwen4_nvfp4.sh`](../m1000/launch_qwen4_nvfp4.sh) 将专家换页调整为**默认开启**：
- `XIAOTU_EXPERT_PAGING` 默认值由 `"0"` 改为 `"1"`（默认 `XIAOTU_EXPERT_SLOTS=64`、`XIAOTU_EXPERT_PREFETCH=1`、`CONTEXT_LENGTH=32768`、`MAX_TOTAL_TOKENS=32768`）；
- **缺失安全回退**：启动前检查 `${XIAOTU_EXPERT_PACK_DIR}/manifest.json`，若衍生打包目录不存在则告警并自动回退至 `XIAOTU_EXPERT_PAGING=0`（`4096 / 8192`）；
- **零环境变量实机复测 `[实测]`**（`unset XIAOTU_EXPERT_PAGING XIAOTU_EXPERT_SLOTS XIAOTU_EXPERT_PREFETCH XIAOTU_EXPERT_PACK_DIR && PORT=31021 bash launch_qwen4_nvfp4.sh`）：
  - `Load weight end. elapsed=11.91 s`、`KV Cache #tokens: 32768`、`avail mem=12.86 GB`；
  - 对话请求 `"Compute 17 * 23 and explain briefly in Chinese."` 返回准确结果 `17 * 23 = 391`（总耗时 `26.33 s`，可用内存 `9,164 MiB`，**`Swap = 760 -> 760 MiB`（`Swap Δ = 0 MiB`）**）；
  - 测试完毕洁净退出，无残留 `sglang` 进程。
- **秒级回滚**：`export XIAOTU_EXPERT_PAGING=0` 后启动即可立即切回原有全量加载基线；`/home/lf/models/Qwen4-35B-A3B-NVFP4-extents` 为独立只读衍生目录，不影响原模型权重完整性。
