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
- `python3 -m unittest -v tests/test_phase2_mailbox_and_planner.py`：**6/6 PASS**（`0.451s`）
- `python3 -m unittest -v tests/test_sticky_router_and_numa.py`：**6/6 PASS**（`1.935s`）
- `python3 probe/expert_profile.py --selftest`：**ALL PASS**
- `py_compile` 全部改动文件通过，且验证 `XTS_DECODE_MAILBOX` 默认值为 `"0"`、`HOT_EXPERTS_PLAN_JSON` 默认为空。

---

## 5. 默认关闭门控与回滚说明 `[源码]` `[推断]`

- **默认行为零变更**：在未显式设置环境变量时，`XTS_DECODE_MAILBOX` 为 `"0"`、`HOT_EXPERTS_PLAN_JSON` 为 `""`，`tools/qfnmx_cpu_moe.py` 走原有 `@eager_on_graph` + `XTUP`/uniform 路径。
- **启用方式（后续 GPU 4 离线全模型验证时）**：
  - `export HOT_EXPERTS_PLAN_JSON=/path/to/balanced_plan.json`
  - `export XTS_DECODE_MAILBOX=1`（需先按 `tools/build_musa_moe_mailbox.sh` 编译 `libmusa_moe_mailbox.so` 并置于 `QFNMX_SO_DIR` 或 `XTS_MAILBOX_SO`）
- **秒级回滚**：
  - `export XTS_DECODE_MAILBOX=0`（或移除该环境变量）即切回原有断图路径；
  - `unset HOT_EXPERTS_PLAN_JSON` 即切回 `HOT_EXPERTS_TABLE` / `HOT_EXPERTS_PER_LAYER`。
- `[推断]` 真实端到端模型 decode 吞吐收益仍依赖后续在 **GPU 4** 完整 `ds41f` 权重下的冷/热专家比例、实际 `cpu_prefill` 计算耗时以及共享专家重叠度实测确认。
