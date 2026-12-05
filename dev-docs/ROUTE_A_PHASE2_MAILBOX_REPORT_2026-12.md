# Route A Phase 2 实施报告：S5000 无锁环形 Mailbox 与 CPU/GPU 均衡热专家规划器

> 分支：`feat/route-a`（基于 `v0.2.0` `08d099c`）  
> 硬件范围：仅在 S5000 **GPU 4**（隔离容器 `qwen4-s5000-gpu4`，`MTT S5000 cap 3.1`，`torch 2.11.0.post2+musa5.2.0`）验证；**未触碰 GPU 0–3（`qfn-tp4-serve` 在线服务）及 A100**。

---

## 1. Phase 2 目标与实现概览 `[源码]`

1. **打破 S5000 Decode 40 层 `MUSAGraph` 断图瓶颈**  
   - 原实现（`[源码]` `tools/qfnmx_cpu_moe.py`）：decode 阶段每层调用 `d2h_ev.synchronize()` / `current_stream().synchronize()` 并通过 `@eager_on_graph` 退化为 Eager 执行（40 次 GPU↔Host 断图）。
   - 新组件：
     - `tools/csrc/musa_moe_mailbox.mu` + `tools/build_musa_moe_mailbox.sh` -> `libmusa_moe_mailbox.so`（`64K`）
     - `tools/musa_moe_mailbox.py`（`MusaMoeMailbox` Python `ctypes` 封装）
     - 在单条未打断 `MUSAGraph` 内完成：`musaMemcpyAsync(D2H x)` -> `mailbox_doorbell_submit_kernel` -> 后台 CPU NUMA-1 worker -> `mailbox_wait_kernel` -> `musaMemcpyAsync(H2D cold_out)` -> `mailbox_merge_kernel`。
2. **均衡热点专家配额规划器（Min-Max Load Balancing DP）**  
   - 原 `hot_expert_table.py:allocate_slots` 仅按均匀或全局频次最大化 `hit_rate`，忽视各层在 CPU/GPU 异构并行下应最小化 `sum_l max(T_gpu(l), T_cpu(l))`。
   - 新实现（`tools/hot_expert_table.py`）：`LayerCostModel`、`layer_step_cost_us`、一维动态规划 `allocate_slots_balanced`、`save_quota_plan` / `load_quota_plan`，并接入 `probe/expert_profile.py --plan-balanced`。
3. **默认零侵入接入（Opt-in 开关）**  
   - `tools/hot_expert_pool.py:split_hot_cold_and_d2h` 新增可选参数 `do_d2h: bool = True`。
   - `tools/qfnmx_cpu_moe.py` 新增可选环境变量 `XTS_DECODE_MAILBOX`（**默认 `"0"`**）及 `HOT_EXPERTS_PLAN_JSON`（默认 `""`）。

---

## 2. S5000 GPU 4 微诊断与关键根因定位 `[实测]`

在 `qwen4-s5000-gpu4`（NUMA 1，CPU 64 绑定 GPU 4 `0000:83:00.0`）上的隔离微诊断揭示了 MUSA 5.2 混合执行的 4 个关键事实（均 `[实测]`）：

| 诊断项 | 实测耗时 | 结论与修复 |
|---|---|---|
| Host 57 KB 读 + 114 KB 写（`musaHostAlloc Default/Mapped` vs `aligned_alloc + musaHostRegister`） | 全为 **`1.92–1.95 us`** | `musaHostAlloc` 在该主机具备完整 CPU Cacheable 带宽，无需替换分配器 |
| 40 层 `mailbox_merge_kernel` 读取标记位 | `C1` `volatile` PCIe mapped flag：**`6.056 ms`**（151.4 us/layer）<br>`C2` 设备 HBM `d_slot_n_miss`：**`0.163 ms`**（4.1 us/layer） | **主因定位**：多块并发读 Mapped PCIe `SlotDesc.n_miss` 触发 `37x` 性能雪崩；改为由 `submit_kernel` 同步写入 HBM `d_slot_n_miss[slot_idx]` |
| 40 层图内 CPU 同步原语对比（无回调空载） | Mailbox 纯 doorbell 往返：**`0.397 ms`**（9.9 us/layer）<br>`musaLaunchHostFunc`（noop）：`0.014 ms`；含 57KB D2H + 1.93us CPU calc + 114KB H2D：**`3.811 ms`**（95.3 us/layer） | MUSA 5.2 图内 `musaLaunchHostFunc` 串联 DMA 成本远高于无锁环形 Mailbox |
| D2H DMA 节点拆分与竞态修复 | 3xD2H+1xH2D `0.724 ms` vs 1xD2H+1xH2D `0.483 ms`；`mb_reset_seqs` 未停 worker 曾导致 1/8000 `completed_cmds=7999` 竞态 | 增加 `InlineSlotIdx`（`T*K <= 256`）由 `submit_kernel<<<1,64>>>` 内联写入 mapped `ids/wts`，配合全 CTA `__threadfence_system()`；`worker_loop` 在 `done_seq=req` 前更新 `completed_cmds/seen_seq`；`mb_reset_seqs()` 重置前停启 worker |

此外，在 `musa_moe_mailbox.mu:detect_gpu_local_cpu()` 中通过 `musaGetDevice` + `musaDeviceGetPCIBusId` -> `/sys/bus/pci/devices/0000:83:00.0/numa_node`（实测返回 `numa_node=1`）自动将轮询线程绑定至 GPU 4 所属 NUMA 1 核心。

---

## 3. GPU 4 Mailbox Benchmark 结果（`dev-docs/route_a_p2_mailbox_gpu4.json`） `[实测]`

测试脚本：`probe/bench_musa_mailbox.py --budget-s 1.5`（40 层，`H=7168`，`K=8`，总耗时 `5.90 s`）。

### Test 1：40 层不断图 `MUSAGraph` 200 次交替输入一致性
- `bs=1`：`200` 次 replay，`differ=True`，`eager_max_abs_err=7.6e-05`，`graph_200replay_max_abs_err=7.6e-05`，`submitted=8000`，`completed=8000`，`timeout_errors=0`。
- `bs=4`：`200` 次 replay，`differ=True`，`eager_max_abs_err=0.000107`，`graph_200replay_max_abs_err=0.000107`，`submitted=8000`，`completed=8000`，`timeout_errors=0`。

### Test 2：Zero-Miss 快路径跳过验证（`bs=4`，前 20/40 层 `counts_gpu[0]==0`）
- `replays=11`：`delta_skipped_zero_miss_cmds=220`（`11 * 20`），`delta_completed_cmds=220`，`differ=True`，`max_abs_err=0.0`，`timeout_errors=0`。

### Test 3：40 层端到端时延与 GPU/CPU 重叠验证
| `bs` | Mode A (`stream.sync`) | Mode B (`d2h_ev.sync`) | Mailbox (`sync_ms`) | Mailbox (`gpu_event_ms`) | 相对 Mode A | 相对 Mode B | Overlap Probe (`gpu_heavy=3.24ms` + `cpu_150us×40=6.00ms`) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `6.253 ms` | `4.149 ms` | **`2.528 ms`** | `2.450 ms` | **`2.47x`** | **`1.64x`** | `7.130 ms` vs 串行 `9.245 ms`（**`1.30x`**） |
| 4 | `6.157 ms` | `4.227 ms` | **`2.779 ms`** | `2.710 ms` | **`2.22x`** | **`1.52x`** | `7.365 ms` vs 串行 `9.240 ms`（**`1.25x`**） |

---

## 4. 均衡热专家配额规划器离线模拟与单元测试 `[实测]`

在 40 层混合偏斜负载（20 层高集中 Zipf `alpha=2.1` + 20 层平缓分布 `alpha=0.55`，`E=128`，全局预算 `640` slots，`min_slots=2`，`max_slots_per_layer=40`，`LayerCostModel(top_k=6, t_gpu_base=40, t_gpu_per_expert=20, t_cpu_base=30, t_cpu_per_expert=40)`）下实测：

| 分配策略 | Step 预测耗时 (`step_us`) | 全局 Hit Rate | 平均层间失衡 `avg_imbalance_us` | 相对本策略增速 |
|---|---:|---:|---:|---|
| `balanced`（1D-DP） | **`5800.19 us`** | `62.52%` | **`56.42 us`** | 基线（高集中层均值 `2.0` 槽，平缓层均值 `30.0` 槽） |
| `greedy_freq` | `6364.53 us` | `66.93%` | `90.78 us` | 均衡 DP 快 **`1.0973x`**（贪心过拟合易命中层，拖累慢层） |
| `uniform` | `6903.61 us` | `63.58%` | `114.29 us` | 均衡 DP 快 **`1.1902x`** |

离线生成计划示例：
```bash
python3 probe/expert_profile.py /path/to/rdump.bin \
  --layers 40 --budget 640 --min-slots 2 --max-slots-per-layer 40 \
  --plan-balanced /path/to/balanced_plan.json
```

本地回归验证全部通过：
- `python3 -m unittest -v tests/test_phase2_mailbox_and_planner.py`：**6/6 PASS**
- `python3 -m unittest -v tests/test_sticky_router_and_numa.py`：**6/6 PASS**
- `python3 probe/expert_profile.py --selftest`：**ALL PASS**
- `py_compile` 全部改动文件通过，且验证 `DECODE_MAILBOX` 默认值为 `"0"`、`HOT_EXPERTS_PLAN_JSON` 默认为空。

---

## 5. 默认门控与回滚说明 `[源码]`

- **默认行为保持保守（`DECODE_MAILBOX="0"`）**：经 §6 实测验证门控裁决，不强制开启会引起全模型 E2E 负收益的 Mailbox 路径；默认继续走已充分优化的 `@eager_on_graph` + `d2h_ev.sync` 路径。
- **独立启用均衡规划表（可直接采纳）**：
  - `export HOT_EXPERTS_PLAN_JSON=/path/to/ds41f_balanced_1280.json`
- **Mailbox 调试启用与秒级回滚**：
  - `export XTS_DECODE_MAILBOX=1` 开启（`0` 或不设即回退）。

---

## 6. S5000 GPU 4 全权重 `DeepSeek-V4.1-Flash-1017` E2E 补测与最终裁决 `[实测]`

为验证全模型真实 `tok/s` 收益（脚本 [`probe/bench_ds41f_p2_e2e.py`](../probe/bench_ds41f_p2_e2e.py)，结果 [`dev-docs/route_a_p2_ds41f_e2e_gpu4.json`](route_a_p2_ds41f_e2e_gpu4.json)），首先修复 4 处集成缺陷（`tools/qfnmx_cpu_moe.py` 中 `_env("XTS_DECODE_MAILBOX")` 双前缀、热身期非捕图态缺流同步导致的 GIL 饥饿、`HOT_EXPERTS_PLAN_JSON` 环境变量直读及多余 pinned buffer 分配；`tools/musa_moe_mailbox.py` 默认 `spin_limit=1e9`），随后基于真实 40 层轨迹 `/h/probe/route_multi.bin`（`19,080` 条记录）生成 `ds41f_balanced_1280.json`（离线模拟 `balanced=5253.39 us` vs `uniform=5319.21 us` / `greedy=5320.94 us`），并在隔离的 **GPU 4**（未触碰 GPU 0–3）跑完四组端到端实测：

| 实验组 | 配置摘要（全部 `budget=1280`） | `bs=1` 中位 (`tok/s` / `ms/tok`) | `bs=4` 中位汇总 (`tok/s`) | 稳态 `Decode batch` 峰值 | 确定性与状态 |
|---|---|---:|---:|---|---|
| **Run A（基线）** | `DECODE_MAILBOX=0` + `hot_multi.xtup`（非 DSPARK） | `17.86 tok/s`（`56.00 ms`） | `43.82 tok/s` | `bs=1: 19.38` / `bs=4: 56.52 tok/s` | `sha=3404d78a2a`，`hot=43.6%` |
| **Run B（Mailbox）** | `DECODE_MAILBOX=1` + `hot_multi.xtup`（非 DSPARK） | **`12.71 tok/s`（`78.69 ms`，`-28.8%`）** | `32.48 tok/s`（`-25.9%`） | `bs=1: 13.86` / `bs=4: 41.93 tok/s` | 与 Run A 逐字节同哈希（`sha=3404d78a2a`），`0` 错误 |
| **Run C（1D-DP 均衡规划）** | `DECODE_MAILBOX=0` + `ds41f_balanced_1280.json`（非 DSPARK） | `17.96 tok/s`（`55.68 ms`，单轮 `18.14`，`+0.6%`） | **`44.46 tok/s`**（单轮 `45.85`，`+1.5%`） | **`bs=4: 58.39 tok/s`** | `hot=43.1%`，连贯准确 |
| **Run D（峰值 DSPARK）** | `DECODE_MAILBOX=0` + `ds41f_balanced_1280.json` + **`DSPARK block=3`** | **`20.54 tok/s`（`48.68 ms`，`+15.0%`）** | `33.68 tok/s`（单轮 `39.12`） | `bs=1: 23.50 (accept=2.31–2.44)` | `T=16` 受限于 `max_gpu=24` |

### 6.1 Run B 真实 E2E 倒退根因定位 `[源码]` `[实测]`
1. **Attention 层仍然存在 40 次 `@_eager_on_graph(True)` 断图**（`musa_prefill_opt.py:953` `_bcg_decode_index_topk`），因此仅移除 MoE 的 `@eager_on_graph` 仍未实现单图闭环（依然保持 40 段分段重放）。
2. **Python GIL 乒乓串行化**：`xiaotu_moe` C++ 绑定 `binding.cpp:1522`（`cpu_prefill`）未加 `py::gil_scoped_release`；在 40 段 Attention 断图期间主线程持续持有 GIL，而 `worker_loop` 每层需通过 Python `ctypes.CFUNCTYPE`（`_mb_cpu_cb`）抢占 GIL 调用 `cpu_prefill`，GPU 自旋核同步空等，单层额外增加 `~567 us`（合计 `+22.69 ms/tok`）。
3. **跨 NUMA 线程迁移**（`[源码]`）：`xiaotu_moe/csrc/scheduler/backend.cpp:95` 对 `thread_id=0`（即 `worker_loop` 线程）执行 `numa_bind(0)`，将原本绑定在 NUMA 1 的轮询线程迁移到跨 Socket 的 NUMA 0。

### 6.2 最终裁决 `[实测]`
- **`XTS_DECODE_MAILBOX` 保持默认 `"0"`（NO-GO 合入默认开启）**：在 Attention 断图未移除且 `cpu_prefill` 仍走有 GIL 限制的 Python 回调前，强制开启 Mailbox 属于明确负收益；
- **场景化最佳性能推荐**：
  - `ds41f` **单并发低延迟首选（Run D）**：`DECODE_MAILBOX=0 + ds41f_balanced_1280.json + DSPARK block=3` -> **`20.54 tok/s`（`48.68 ms/tok`，较基线快 `+15.0%`）**；
  - `ds41f` **多并发吞吐首选（Run C）**：`DECODE_MAILBOX=0 + ds41f_balanced_1280.json`（关闭 DSPARK，避免 verify `T=16` 超出 `HOT_EXPERTS_MAX_GPU=6:24` 上限压低命中率至 `29.4%`）-> **`44.46 tok/s`（稳态 decode 峰值 `58.39 tok/s`）**。

### 6.3 DSPARK `block_size=3 / 5 / 7` 窗口扫频补充结论（2026-12-05）`[实测]`
同口径在 GPU 4 + `ds41f_balanced_1280.json` 下补测原生 `block=5`（`runE_dspark5`）与外推 `block=7`（`runF_dspark7`，触发 `dspark_config.py:136` mismatch warning 但可完整双图运行），详见专项报告 [`dev-docs/DSPARK_BLOCK_SIZE_FEASIBILITY_2026-12.md`](DSPARK_BLOCK_SIZE_FEASIBILITY_2026-12.md) 与原始数据 [`dev-docs/route_a_dspark_sweep_gpu4.json`](route_a_dspark_sweep_gpu4.json)：
- **通用英文生成随 `block_size` 单调变慢**：`block=3`（`20.54 tok/s`）> `block=5`（`18.42 tok/s`）> `block=7`（`16.61 tok/s`，比无 DSPARK 的 Run C 慢 `-7.5%`），原因在于英文 `accept len` 停滞在 `2.00–2.44`，但 verify 行数翻倍且 `HOT_EXPERTS_MAX_GPU=6:24` 截断导致 `bs=4` 热池命中率从 `29.4%` 跌至 `20.1%`（同时 KV 上限从 `4,660,224` 降至 `2,766,336`）。
- **结构化/高可预测模板存在局部正收益**：`json_squares`（160 tok）下 `block=7` 达到 `accept len=7.19`（突破 `block=5` 的 `6.00` 上限），提速至 `47.08 tok/s`（vs `block=5` `44.23 tok/s`）；生产通用配置仍锁定单并发 `block_size=3`、多并发关闭 DSPARK。
