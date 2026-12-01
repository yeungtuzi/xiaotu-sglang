# ds41f decode 新方向：热专家驻留 + 固定开销压缩（2026-11-30 用户定）

> 用户 2026-11-30 指示（原话要点）：
> 1. **暂时放弃 DSPARK**，转为提升**原始 decode** 性能；
> 2. **取消层常驻，改为热专家常驻**（参考 `xiaotu-llm` 的热专家表；该项目在 A100 上
>    **5% 专家驻留即 30%+ 命中率**，本项目显存更宽裕，可期待更高命中）；
> 3. **压缩固有的固定开销**，尝试**更大的融合算子**。

## 0. 起点与依据

| 项 | 值 | 来源 |
|---|---|---|
| decode 基线（`dec10`，无 spec） | `bs=1` 56.5 ms/step（17.7 tok/s）、`bs=4` 46.26 tok/s | `实测`（HANDOFF §1） |
| DSPARK 双图 | `bs=1` 9.89 tok/s、`bs=4` 20.50 tok/s ⇒ 更慢，暂停 | `实测`（`DECODE_P1_FINDINGS` §13） |
| 每步 CPU MoE 计算量 | 40 层 × 178 µs ≈ 7.1 ms（T=1） | `实测`（`moe_variant_bench`） |
| ⇒ 固定开销占每步大头 | 56.5 ms 步时里 MoE 计算仅 ~7 ms | `推断`（据上两行） |

⇒ 结论：**瓶颈不在 CPU 算力，而在每步固定开销**（D2H + 同步 + 逐层调用/拷贝），
热专家驻留的价值是**把一部分 MoE 算力搬到本来就空闲的 GPU 上并行**，同时减少 CPU 侧需要做的专家数；
真正的收益上限取决于命中率与 H2D/D2H 固定成本的相对比例。

## 1. 现状代码（已存在，勿重复实现）

- `tools/qfnmx_cpu_moe.py::_get_hot_pool` / `_engine_decode`：GPU 热专家分流的接线已经存在，
  开关 `HOT_EXPERTS_PER_LAYER`、`HOT_EXPERTS_ACTIVE`、`HOT_EXPERTS_MAX_GPU`（`T1:T4` 两个上限）、
  `HOT_EXPERTS_WINDOW`。
- `tools/hot_expert_pool.py::LayerHotPool`：每层 GPU 池（FP8 E4M3 + E8M0 block-32），
  `split_and_update()` 分流，`_maybe_swap()` 按窗口/hyst 自适应换入换出；
  **`_load_slot()` 已经在覆盖共享 staging 前 `stream.synchronize()`** ⇒ dec11 的 async DMA race 已消除，
  但换入成本仍是「4 次 pinned 拷贝 + H2D(34.8 MiB) + 2 个 MXFP4→FP8 unpack kernel」。
- ⚠️ 当前池是**先到先得填充**（`used_slots` 递增）再靠 swap 收敛 ⇒ 冷启动阶段命中率低；
  新方案要**用离线画像表做种子**。

## 2. 显存账（`源码`：`hot_expert_pool.py:225-228`）

单槽 = `2I·H`(w13, uint8) + `2I·(H/32)`(s13) + `H·I`(w2) + `H·(I/32)`(s2)
= 23,592,960 + 737,280 + 11,796,480 + 368,640 = **36,495,360 B ≈ 34.8 MiB**

| 每层槽数 | 占 384 专家 | 全 40 层显存 | 备注 |
|---:|---:|---:|---|
| 8 | 2.1% | 11.1 GiB | 保守 |
| 12 | 3.1% | 16.7 GiB | |
| **16** | **4.2%** | **22.3 GiB** | ≈ xiaotu-llm 的 5% 量级，首选 |
| 24 | 6.3% | 33.4 GiB | 需压 KV |
| 32 | 8.3% | 44.6 GiB | 超过 `dec10` 的 44.31 GB 余量，不可行 |

⇒ 目标区间 **12–24 槽/层**，具体由命中率曲线决定（见 §3）。KV 目标仍为 `4×512K`（2.097M token）。

## 3. 离线画像工具（本轮已完成，纯 CPU）

`probe/expert_profile.py`（从 `xiaotu-llm/scripts/expert_profile.py` 移植）：

- `coverage()`：in-sample top-N 覆盖率（上界）；
- `loo_hit_rate()`：**k 折留一**命中率（用其余折的 top-N 预测本折，防 in-sample 自欺）；
- `lru_sweep()`：全局 `(layer, expert)` LRU 的会话级命中率曲线（含 `base_frac` 保护段，Strata 形状）；
- `allocate_slots()`：**全局槽预算 → 各层槽数**的贪心边际收益分配（层间热度不均时优于均匀分配）；
- `emit_table()`：导出 XTUP v0 钉选表（与 `expert_pool.load_pin_table` 对齐）。
- `--selftest`：12 条机械用例（覆盖率/留一/LRU/分配），`ALL PASS`。

## 4. 采集运行（需要一次启停，作里程碑）

路由转储在 C++ 引擎里已实现且**默认零成本**（`binding.cpp xtu_rd`，`XIAOTU_ROUTING_DUMP=<file>`），
本机全部 `_xiaotu_moe_C_*.so` 变体都带该符号（`实测` `strings | grep -c XIAOTU_ROUTING_DUMP` = 1）。

计划：以 `dec10` 生产配置 + `XIAOTU_ROUTING_DUMP=/h/probe/route_ds41f.bin` 起一次实例，跑
「bs=1 × 256 token + bs=4 × 128 token」标准载荷各若干条，落盘后即停；随后**全部离线**分析：

1. `python3 probe/expert_profile.py route.bin --slots 4,8,12,16,24 --lru 320,480,640,960`
2. 用 §2 的显存表把命中率换算成「每步省下的 CPU 专家数」；
3. 若 held-out 命中率在小池（≤16/层）达不到 xiaotu-llm 的 30% 量级 ⇒ 先查 top-k 分布与层间差异，
   再决定是否改用 `allocate_slots()` 的非均匀分配。

## 5. 后续实施顺序（每步先离线验证，再里程碑）

> **进度（2026-11-30 第 1 轮）**：第 1、2 步已完成并通过离线单测（见 §5.1），代码已部署进容器
> 并 `py_compile` 通过；第 3、4 步待做。

1. ✅ **种子表装载**：`LayerHotPool(seed_experts=...)` + `seed_prior`（避免种子在首次 swap 就被判为最冷）；
2. ✅ **非均匀槽位**：`XTS_HOT_EXPERTS_TABLE` / `XTS_HOT_EXPERTS_BUDGET` / `XTS_HOT_EXPERTS_MIN_PER_LAYER`
   驱动 `_hot_table_plan()`，按 §3 的贪心边际收益给每层不同 `num_slots`；
3. **换入成本优化**：`_load_slot` 的 4 次 pinned 拷贝可合并为一次连续 staging（w13+w2+scales 一次 H2D），
   并用 2~3 个 staging 环交替以避免同步等待；
4. **固定开销压缩 / 更大融合算子**（用户第 3 点）：优先看每步 40 次的
   `ids/wts/x` 三次 D2H + 一次同步 + `out_gpu` H2D 回写，能否合并成一次批量传输；
   再评估把「attention + dense + shared-expert + routed-MoE 汇总」的相邻小算子做更大的融合。
5. 里程碑判据：`bs=1` ≥ 60 tok/s（步时 ≤ 50 ms）或 `bs=4` ≥ 55 tok/s，且输出与基线一致（同 prompt 逐字比对）。

## 6. 判据纪律

- 任何命中率数字必须标 `in-sample` 还是 `held-out`；只用 held-out 做决策；
- 任何加速结论必须给「基线 / 改动后 / 差异来源」三列，且注明是否改了 KV 或显存分数；
- 未过离线验证的改动不进主代码（`AGENTS.md` §0.-1 第 5 条）。


## 5.1 本轮落地的代码与验证（2026-11-30，全离线）

| 文件 | 作用 |
|---|---|
| `tools/hot_expert_table.py` | XTUP v0 读取（魔数/版本/截断/越界校验）、`per_layer_ranking`、`allocate_slots`（全局预算→每层槽数）、`plan_seed`（种子清洗） |
| `tools/hot_expert_pool.py` | `LayerHotPool(seed_experts, seed_prior)`：初始化即按表钉选，`used_slots/seeded` 记账 |
| `tools/qfnmx_cpu_moe.py` | `_hot_table_plan()`（带缓存、坏表降级为空计划）+ `_get_hot_pool` 按层取槽数与种子 |
| `probe/hot_expert_table_test.py` | 读取/校验/分配/种子 28 项断言（`ALL PASS`，纯 CPU） |
| `probe/hot_pool_seed_test.py` | 池记账 12 项（容器内，`_load_slot` 打桩，`ALL PASS`） |
| `probe/hot_table_plan_test.py` | 表→每层计划的集成 8 项，含坏表/无表降级（容器内 `ALL PASS`） |
| `tools/run_dec10_prod.sh` | 生产启动脚本入仓（此前只存在于容器 `/h/probe/run_dec12.sh`） |
| `tools/run_collect_routes.sh` | 采集用：生产配置 + `XIAOTU_ROUTING_DUMP=/h/probe/route_ds41f.bin` |

⚠️ 两种写法不一样（**这里踩过坑**）：
- **shell 环境变量**要带前缀：`XTS_HOT_EXPERTS_TABLE` / `XTS_HOT_EXPERTS_BUDGET`；
- **`/h/probe/xts_env` 热配置文件里的键不带前缀**（`HOT_EXPERTS_TABLE=...`），
  因为 `_env()` 先按原始名字查热文件，查不到才去看 `os.environ["XTS_" + name]`。
  里程碑 1 曾把 `XTS_OP_TIMING=1` 写进启动脚本而热文件里是 `OP_TIMING=0`，结果 `[op-t]` 没输出。
- 开关脚本：`bash /h/probe/xts_env_hot.sh on [slots]` / `off`（会留 `xts_env.bak_hot`）。

## 7. 固定开销拆解（第 2 轮，纯 CPU micro bench）

`probe/layer_overhead_bench.py`（容器内，CPU-only，T=1/K=6/H=5120 真实形状）：

| 组成 | µs/层 | 折算 40 层 |
|---|---:|---:|
| `_env()` 查表（10 个键） | 9.11 | 0.36 ms |
| `_conv_bufs()` 查表 | 0.16 | 0.01 ms |
| `.tolist()`（ids+wts） | 0.49 | 0.02 ms |
| `split_and_update`（槽 8/16/24） | 3.08 / 3.09 / 3.07 | 0.12 ms |
| **wrapper 合计 @16 槽** | **12.85** | **0.51 ms** |

⇒ 结论（`实测`）：**Python 侧每层固定开销只有 ~13 µs，全 40 层 0.5 ms，占 56.5 ms 步时的 <1%**。
因此 `[eng-t]` 里看到的 `pre≈0.95 ms（sync≈0.93）` 与 `call≈0.78 ms` **不是 Python 开销**，
而是 **`stream.synchronize()` 等 GPU 排空** 与 **C++ 引擎调用本身**（含线程交接/spin）。

对第 (3) 项的指导（`推断`，据上表）：
- 不要再去微优化 Python（`_env`、`tolist`、dict 查表）——天花板 0.5 ms/步；
- 真正的固定开销在 **GPU↔CPU 串行**：每层「GPU 算完 → 同步 → CPU 算 → 回写」使 GPU 在 CPU 阶段空闲、
  CPU 在 GPU 阶段空闲。要压缩它只能做**跨层流水**（层 L 的 MoE 与层 L+1 的 attention 并行）
  或**更大融合**（把多层的 D2H/同步合并成一次）；
- 引擎调用内部的 ~0.6 ms 非计算开销（0.78 ms call vs 0.178 ms 计算）需要下一步用
  `XIAOTU_MOE_SPIN_IDLE_US` 与线程数做 micro bench 标定（纯 CPU，可离线）。

## 8. 引擎调用地板与线程/自旋标定（第 3 轮，纯 CPU micro bench）

`probe/engine_latency_bench.py`（容器内，生产变体，T=1，真实形状；`spaced` = 每 1 ms 调一次，
`wake` = `spaced − back2back − 1000 µs`）：

| threads | spin_us | T1 back2back | T1 spaced | wake | T6 back2back |
|---:|---:|---:|---:|---:|---:|
| 32 | 300 | **280.5** | 1411.3 | 130.9 | 1581.7 |
| 32 | 5000 | 310.6 | 1407.7 | 97.1 | 1489.5 |
| 32 | 20000 | 308.8 | 1435.5 | 126.7 | 1528.3 |
| 64 | 300 | 305.2 | 1389.5 | 84.4 | 1494.2 |
| 64 | 5000 | 311.5 | 1371.7 | 60.2 | 1500.7 |
| **64** | **20000** | 316.5 | **1371.2** | **54.7** | 1487.7 |
| 128 | 300 | 311.6 | 1378.6 | 67.0 | 1548.9 |
| 128 | 5000 | 313.4 | 1395.0 | 81.7 | 1557.0 |
| **128（生产）** | **20000** | 312.5 | 1416.3 | **103.8** | 1590.0 |

结论（`实测`）：

1. **引擎调用地板 ≈ 0.28–0.32 ms/层**（T=1）；折算 40 层 11–13 ms/步。
2. 线程/自旋调优收益有限：生产 `(128, 20000)` → `(64, 20000)` 只省 **1.8 ms/步**（约 3%）。
   `XIAOTU_MOE_THREADS=32 + SPIN=300` 的 back2back 最低（280.5 µs），可作下一里程碑候选。
3. 但生产实测 `call ≈ 0.78 ms/层` 比地面高 **~0.45 ms/层（≈18 ms/步）**，这段不是引擎本身：
   属于与 GPU 侧线程/驱动的争用、以及每步专家不同导致的缓存未命中路径。
4. ⇒ 第 (3) 项剩下的主战场是**跨层流水**：步时 ≈ GPU 25 ms + CPU 31 ms 串行；
   若把层 L 的 CPU MoE 与层 L+1 的 GPU attention 并行，理论上限 ≈ `max(25, 31) ≈ 31 ms/步`
   （≈28% 收益），远大于线程调优的 3%。

### 下一里程碑的 env 候选（需一次启停验证）

- `XIAOTU_MOE_THREADS=64`（当前 128）、`XIAOTU_MOE_SPIN_IDLE_US=5000`（当前 20000）：
  离线预期 −1.8 ms/步，先把这个免费的 3% 收掉；
- 同时开 `XTS_HOT_EXPERTS_TABLE` 前需先有真实路由轨迹（仍需采集运行）。

## 9. 更正：decode 是严格层串行，且 CPU/GPU 的真实占比要按 dec10 读（第 4 轮）

### 9.1 更正第 3 轮的错误结论

第 3 轮曾写「跨层流水可把步时降到 `max(GPU, CPU)`，约 +28%」。**该结论错误**：decode 里
层 L+1 的输入就是层 L 的输出（含 MoE 残差），**同一条请求的层间无法流水**；
第 3 轮引用的 `[eng-t]`（pre 0.95 / sync 0.93）来自 `dec04`（另一套更慢的配置，step 185–198 ms），
不是基线。基线要看 `dec10`。

### 9.2 基线 `dec10` 的真实分解（`实测`，`ds41f_dec10.log`，step=56.5 ms）

| 项 | µs/层 | 40 层 | 占比 |
|---|---:|---:|---:|
| `pre` 中的 `copy`（3 次 pinned D2H） | 30 | 1.2 ms | 2% |
| `pre` 中的 `sync` | **820** | **32.8 ms** | 58% |
| `call`（C++ 引擎，含计算） | 350 | 14.0 ms | 25% |
| `post`（H2D 回写等） | 40 | 1.6 ms | 3% |
| 其余（GPU attention/dense 等非 MoE 部分） | — | 7.3 ms | 13% |

### 9.3 但 `sync` 的 32.8 ms 不是同步开销（`实测`，`probe/musa_sync_cost.py`，GPU2 空闲）

| 模式 | µs/次 | 折算 40 层 |
|---|---:|---:|
| `sync_idle`（队列空） | 34.5 | 1.4 ms |
| `copy3_sync`（当前模式） | **73.8** | 3.0 ms |
| `copy3_event`（事件代替流同步） | 74.0 | 3.0 ms |
| `copy3_sync_gpu`（前面挂 ~0.2 ms GPU 工作） | 207.8 | 8.3 ms |
| `batch8_sync`（8 层合一次同步） | 21.3 | 0.9 ms |

⇒ `sync` 在**空闲 GPU** 上只要 0.07 ms，生产里 0.82 ms 说明它**在等该层真实的 GPU 计算**：
即每层 GPU 工作量 ≈ 0.8 ms（40 层 ≈ 33 ms），而 CPU MoE（call+post）≈ 0.4 ms/层（40 层 ≈ 16 ms），
两者**串行**相加 ≈ 49 ms。**GPU 才是更大的那半边**（58% vs 31%）。

### 9.4 对三个方向的修正结论

1. **热专家（第 2 项）依然有价值，但机理变了**：它不是「把 CPU 从瓶颈里救出来」，而是把一部分 MoE
   从**串行 CPU 尾巴**挪到**与 CPU 重叠的 GPU 流**上（`launch_gpu_hot_experts` 用独立 stream）。
   按 30% 命中估算：CPU 0.40→0.28 ms，GPU 增量被重叠吸收 ⇒ 每层 ≈ 0.80+0.28 ≈ 1.08 ms（−12%）。
   要到 xiaotu-llm 那种量级收益，需要 **hit rate × 覆盖** 更高，这仍需真实轨迹标定。
2. **固定开销（第 3 项）**：Python 侧只有 12.85 µs/层（第 2 轮）；`batch8_sync` 可省 2.1 ms/步（约 4%），
   但要求把 8 层的 D2H 合并——受层间依赖限制，只能**同一层内跨 step 预取**（下一 token 的 id 依赖本层输出），
   实际可做的是**把 sync 从「等整条流」换成「只等拷贝事件」**，需先证明等的是拷贝而非计算（9.3 已证明不是）。
3. **主战场是 GPU 侧那 33 ms**（attention/dense/shared-expert）：FP8 block-32 GEMV 已验证 M=1 无收益，
   剩下是算子融合与 attention 路径；这也解释了为什么 DSPARK 每步 6 行的 GPU 放大会把步时推到 330 ms。

## 10. 里程碑 1 打包（第 5 轮，离线就绪，等一次启停）

一次启停同时回答三个问题，避免反复重启（`AGENTS.md` §0.-1）：

| 产出 | 由谁产生 | 用途 |
|---|---|---|
| 真实路由轨迹 | `XIAOTU_ROUTING_DUMP=/h/probe/route_ds41f.bin` | 算「槽数 vs held-out 命中率」曲线 → 定 12/16/24 槽 |
| 逐算子耗时 | `XTS_OP_TIMING=1` | 拆开 GPU 那 33 ms/步（58%），找融合点 |
| 基线复测 | `probe/bench_milestone1.py` | 同二进制下重测 bs=1 / bs=4，确认与 56.5 ms / 46.26 tok/s 可比 |
| 引擎调优 | `XIAOTU_MOE_THREADS=64`、`SPIN_IDLE_US=5000` | 离线实测 −1.8 ms/步（约 3%） |

- 启动：`bash /h/probe/run_milestone1.sh`（= `tools/run_milestone1.sh`，生产配置 + 上面四项）
- 测量：`python3 /h/probe/bench_milestone1.py --rounds 3 --tokens 64`
  （首请求含引擎构建约 3 分钟，属正常；之后每轮才是稳态）
- 完成判据：`health=200`、`[eng-t]`/`[op-t]` 有输出、`route_ds41f.bin.pid*` 非空、
  `[SUMMARY]` 落在基线带内（bs=1 10–30 tok/s，bs=4 25–70 tok/s）

### 之后的离线分析（不再启停）

```
python3 probe/expert_profile.py /h/probe/route_ds41f.bin --slots 4,8,12,16,24 --lru 320,480,640,960
python3 probe/expert_profile.py /h/probe/route_ds41f.bin --emit-table /h/probe/ds41f.tup --slots 640
python3 probe/hot_expert_table_test.py && python3 probe/hot_table_plan_test.py   # 表可解析、可分配
```

决策表（拿到轨迹后直接套）：

| held-out 命中率 @16 槽/层（640 槽，22.3 GiB） | 结论 |
|---|---|
| ≥ 35% | 直接按 16 槽方案上机（预期每层 CPU 尾巴 0.40→0.26 ms，−11%） |
| 25–35% | 上机，但先做 §9.3 的 sync 批量化（再省 ~4%）叠加 |
| < 25% | 说明路由比 xiaotu-llm 更分散；改用 `allocate_slots` 非均匀分配，或把预算降到 12 槽并把省下的显存给 KV |

## 11. 里程碑 1 结果（2026-11-30 17:12–17:26，一次启停，GPU1/31010）

### 11.1 采集与基线复测

| 项 | 值 | 备注 |
|---|---|---|
| 路由轨迹 | `route_ds41f.bin.pid32821`，**3,521,280 B / 36,560 条记录 / 40 层** | 每层 14,004 对、165–296 个不同专家 |
| bs=1 | 15.35 tok/s（65.2 ms/tok），最长一轮 16.17 | 与基线 17.7 的差主要来自 `XTS_OP_TIMING=1` 与转储开销 |
| bs=4 | 37.57 → 39.42 tok/s | 基线 46.26 |
| `[op-t]` | **未输出** | `/h/probe/xts_env` 里的 `XTS_OP_TIMING=0` 覆盖了启动脚本的 export（`_env()` 先读热配置文件）⇒ 下次要改 xts_env，不能只改启动脚本 |

### 11.2 命中率-池大小曲线（`实测`，held-out 5 折）

| 每层槽数 | 占 384 | 40 层显存 | top-N 覆盖率（上界） | **held-out 命中率** |
|---:|---:|---:|---:|---:|
| 4 | 1.0% | 5.6 GiB | 31.7% | **31.7%** |
| 8 | 2.1% | 11.1 GiB | 43.9% | **43.8%** |
| 12 | 3.1% | 16.7 GiB | 51.5% | **51.4%** |
| 16 | 4.2% | 22.3 GiB | 57.3% | **57.0%** |
| 24 | 6.3% | 33.4 GiB | 65.5% | **65.3%** |

对比 xiaotu-llm（A100，5% 驻留 ≈ 30%+ 命中）：**本项目在 4.2% 驻留就有 57%**，
在 1.0% 驻留已有 31.7%，路由集中度显著更高 —— 与用户预期一致。

全局 LRU（跨层共享池）反而更差：`640 槽（41 GiB 当量）= 48.5%`、`960 槽 = 66.8%`，
因为层内局部性比跨层复用更强 ⇒ **坚持每层独立池**。

### 11.3 分配器缺陷（已修）

`allocate_slots` 原先在没有全局热度序时按「层内出现顺序」建优先级，导致预算全被第一层吃掉
（实测 `budget=640` 只拿到 **17.9%**，而均匀 16 槽是 57.3%）。修法：
`priority`（XTUP 文件体顺序 = 全局频次降序）显式传入；不传时退化为**均匀分配**而不是按层序。

修复后同预算对比（真实轨迹）：

| 预算 | 贪心（带 priority） | 均匀 | 每层槽数范围 |
|---:|---:|---:|---|
| 320 | **44.3%** | 43.9% | 3–12 |
| 640 | **57.5%** | 57.3% | 11–21 |
| 960 | **65.9%** | 65.5% | 17–34 |

⇒ 层间热度差异不大（贪心只多 0.2–0.4 个百分点），**先用均匀 16 槽**最简；贪心留作显存紧张时的备选。

### 11.4 下一步（按 §10 决策表）

16 槽（22.3 GiB）held-out 57% ≫ 阈值 35% ⇒ **可以直接上机**。
表已生成并下发：`/h/probe/ds41f_16.tup`（8,397 条），运行侧只需
`XTS_HOT_EXPERTS_TABLE=/h/probe/ds41f_16.tup` + `XTS_HOT_EXPERTS_BUDGET=640`。
预期收益：每层 CPU MoE 专家对数 6 → 2.58（−57%），按每层 CPU 尾巴 0.40 ms 估约 **−0.10 ms/层 ≈ −4 ms/步（−7%）**；
GPU 侧新增的热专家 GEMV 与 CPU 并行，不占关键路径（需下一次里程碑实测确认）。

## 11. 结论（第 8 轮实测）：**当前 GPU 热专家内核比 CPU 更贵，默认关闭**

`probe/hot_expert_pair_cost.py`（GPU2 空闲、无服务；`XIAOTU_MOE_THREADS=64`、`SPIN_IDLE_US=5000`）：

| T | CPU 边际成本/(专家,该 T 全部 token) | GPU 边际成本/单 token-pair | 57% 命中时的净变化 |
|---|---:|---:|---:|
| 1（bs=1） | **19.0 µs**/pair | **34.1 µs**/pair | **−1.73 ms/步（亏）** |
| 4（bs=4） | **101.2 µs**/专家（4 token） | **31.0 µs**/token-pair ⇒ 124 µs/专家 | **−2.59 ms/步（亏）** |

原因（`源码`+`实测`）：单专家权重 `w13 23.6 MB + w2 11.8 MB ≈ 35 MB`，
- GPU 侧按 1.0–1.3 TB/s 读 ⇒ ~34 µs/pair（与实测 34.1 吻合，**带宽受限**）；
- CPU 侧 AVX-512 BF16 + 64 线程走主机 DDR，实测等效 **~1.8 TB/s** ⇒ 19 µs/pair。

⇒ **在这台机器上，把 pair 从 CPU 搬到 GPU 是把便宜活换成贵活**。
覆盖率高（57%）也救不回来：GPU 增量恒大于 CPU 节省。这与「层常驻」不同——层常驻是把整层权重常驻 GPU，
减少了同步次数；热专家是把每个 pair 的处理位置搬走，带宽账直接对不上。

### 11.1 决策

1. **`HOT_EXPERTS_ACTIVE=0` 保持默认关闭**；`tools/xts_env_hot.sh` 仅用于实验，不进生产配置。
2. 热专家要变成正收益，必须先让 GPU 单 pair 成本降到 **< 15 µs**，两条路（都属内核工程）：
   - **MXFP4 原生 GEMV**（4 bit ⇒ 17.5 MB/pair ⇒ ~14 µs），替代现在的「H2D → FP8 unpack → FP8 GEMV」；
   - **一次 launch 合并多 token/多层**，把 kernel launch 与固定开销摊薄。
3. ⇒ 单卡 decode 的现实收益顺序改为：
   **(a) 同步批量化**（实测 73.8 → 21.3 µs/层，−4.6 ms/步 ≈ −8%）＞
   (b) GPU 侧 op 级融合（需先拿到 `[op-t]` 拆分）＞
   (c) 热专家（当前为负）。

## 12. 更正与前提验证（2026-11-30 用户质询后重测）

### 12.1 前提：GPU 存储系统远快于主机 —— **实测成立**

`probe/bw_premise.py`（GPU2、无服务、同一访问模式：大缓冲流式读）：

| 测点 | 实测 |
|---|---:|
| 主机 DRAM 流式读（64 线程） | **297 GB/s** |
| GPU HBM 流式读（reduce 2 GB） | **1,393 GB/s** |
| 比值 | **4.69×** |

按单专家权重换算（`w13 2I·H/2 + w2 H·I/2 = 17.7 MB` packed；FP8 展开 35.4 MB）：

| 路径 | 每专家理论耗时 |
|---|---:|
| 主机读 packed（297 GB/s） | **59.6 µs** |
| GPU 读 FP8（1393 GB/s） | **25.4 µs**（2.3× 快，尽管字节数 2×） |
| GPU 读 packed / MXFP4 原生 | **12.7 µs**（4.7× 快） |

⇒ **用户指出的隐含前提成立**：显存存取确实远快于主机（4.7×），因此「把专家搬到显存里算」方向正确。

### 12.2 撤回上一版结论

§11 的「GPU 每 pair 比 CPU 贵 / 热专家负收益」**作废**，原因是两次测量错误：
1. 把 GPU 侧 FP8 展开后的 35.4 MB 当成了 CPU 读的字节数（CPU 读的是 packed 17.7 MB）；
2. CPU 侧用 `ids = 0`（所有 pair 同一专家）测到的是**缓存命中**（21.4 µs/pair，等效 828 GB/s），
   而非 DRAM 真实成本。

正确对照（`probe/host_bw_and_pair_cost.py`，同为 T=1）：

| 复用模式 | CPU 每 pair | CPU 等效带宽 |
|---|---:|---:|
| `same`（缓存命中，错误测法） | 21.4 µs | 828 GB/s |
| `hot16`（16 专家热集） | 38.7 µs | 457 GB/s |
| `cold384`（DRAM 冷） | **49.5 µs** | 357 GB/s |
| GPU 池（FP8） | **31.5 µs** | 1,122 GB/s |

⇒ 冷态下 **GPU 每 pair 便宜 ~18 µs**；命中率 57%（3.42 pair/层）时每层省 ~60 µs，
**约 −2.4 ms/步**；若换 MXFP4 原生内核则约 −2.8 ms/步。热专家方向恢复为正面候选。

### 12.3 下一步（离线）

1. 命中率曲线（需真实轨迹，仍未采集）；
2. **MXFP4 原生 GPU GEMV**：目标 < 15 µs/pair（当前 FP8 路径 31.5），使 GPU 相对主机达到 4.7× 的理论优势；
3. 上机启用顺序：`HOT_EXPERTS_PER_LAYER=16`（22.3 GiB，无需表即可先验证机制）→ 有表后切 `XTS_HOT_EXPERTS_TABLE` 做种子。

## 13. 第 1 步结果：单层 M=1 microbench（GPU2、无服务、无 KV）

`probe/decode_layer_m1_bench.py`，权重形状取自 checkpoint layer 1 的 safetensors 头部：

| 部分 | 形状（out,in） | bf16 字节 |
|---|---|---:|
| dense | wq_a 1280×5120、wq_b 32768×1280、wkv 512×5120、wo_a 8192×4096、wo_b 5120×8192 | 140.5 MB |
| gate | 384×5120 | 3.9 MB |
| shared | w1/w3 2304×5120、w2 5120×2304 | 70.8 MB |
| routed ×6 | 同上三形状 ×6 | 424.7 MB |

### 13.1 实测（bf16 resident weights，M=1）

| 项 | 值 |
|---|---:|
| kernel launch 地板（64×64 GEMV） | **12.3 µs/op**，每层约 27 次 launch |
| 逐 op 未融合合计 | 912.9 µs/层 |
| 6 专家堆叠（3 次 launch 代替 18 次） | 654.6 µs/层（**1.4×**） |
| **整层流水（launch 重叠、单次 sync）** | **617.3 µs/层** |
| 实测带宽 | **1,219 GB/s**（HBM 峰值 1,393 的 **87%**） |
| 显存高水位 | allocated 0.47 GB / reserved 0.49 GB |

⇒ **第 1 步判据成立**：GPU 侧 617 µs/层 × 40 层 = **24.7 ms/步 ⇒ 40.5 tok/s**（bf16 权重），
已是 CPU 基线 25 tok/s 的 **1.6×**；而按 checkpoint 真实字节（fp8 dense/shared + mxfp4 experts，
**270 MB/层**）算，带宽地板是 **193.9 µs/层 ⇒ 7.8 ms/步 ⇒ 128 tok/s**。

### 13.2 为什么不是"几百 tok/s"（用户要求的占用分析）

- **不是算力问题**：M=1 只有 1.22 TFLOPS（峰值 90），本来就是访存受限；
- **不是效率问题**：实测 1,219 GB/s ≈ 峰值 87%，算子本身已接近带宽极限；
- **是字节问题**：单 token 必须读 6 个专家的全部权重（270 MB/层），这是单流的**硬地板**：
  `40 × 270 MB = 10.8 GB/步`，按 1,393 GB/s = **7.8 ms/步 = 128 tok/s 上限（bs=1）**；
- **固定开销仍有空间**：12.3 µs/op × 27 ops = 332 µs/层，占 617 µs 的 54%，
  堆叠/融合可把它压到 ~3 次 launch（实测 654→617 µs 已证明方向），
  即 bf16 路径从 40 tok/s 提到 ~55–60 tok/s；fp8/4bit 路径从 128 的天花板往下看，
  融合后的目标区间是 **90–110 tok/s**。

### 13.3 结论与下一步

1. **GPU decode 速度非常高（第 1 步）已确认**：单层 617 µs（bf16）、194 µs（真实字节地板）；
2. 要达到"几百 tok/s"，单流不可能（字节地板 128 tok/s），必须靠 **bs>1 的专家复用**
   （4 个 token 共享同一批专家 ⇒ 每 token 字节 ÷4）；
3. 下一步按用户的第 2 步：**只放热专家命中路径**验证"命中不引入额外延迟"，
   这一步可在同一 microbench 里扩成 16 槽池 + 命中率扫描，仍然不需要启服务。

## 14. 融合与带宽上限（第 9 轮，GPU2、无服务）

### 14.1 实测

| 项 | 值 |
|---|---:|
| HBM 峰值（多种模式） | sum 2 GB **1,307 GB/s**；copy **1,238 GB/s**；单个大 GEMV **1,440 GB/s** |
| 未融合逐 op 合计（27 launch） | 913 µs/层 |
| 流水整层（launch 重叠，单 sync） | 617 µs/层 |
| **融合后整层（6 launch，实测墙钟）** | **577 µs/层，1,305 GB/s ≈ 峰值的 93–100%** |
| T=4（4 token 共享同一批专家） | 584 µs/层 ⇒ 折合 **171 tok/s** |

⇒ **融合把 launch 数从 27 降到 6（−78%），但整层只快 6%**：流水执行时 launch 本来就被 GPU 工作掩盖了。
真正的地板是**带宽**：`752.6 MB/层 ÷ 1.3 TB/s = 577 µs`，实测正好压在这条线上。

### 14.2 由此得到的 decode 目标（bs=1）

| 权重格式 | 字节/层 | 每层 | 40 层/步 | tok/s |
|---|---:|---:|---:|---:|
| bf16（本 bench） | 752.6 MB | 577 µs | 23.1 ms | **43** |
| **checkpoint 真实字节**（fp8 dense/shared + mxfp4 experts） | **270 MB** | ~207 µs | ~8.3 ms | **~121** |
| 同上 + bs=4 专家复用 | 270 MB | ~207 µs | ~8.3 ms / 4 token | **~480（等效）** |

⇒ 与用户判断一致：**单流目标 ~100 tok/s**，几百 tok/s 只能靠 bs>1 复用。

### 14.3 测量方法教训（必须记住）

- 事件计时（`Event.elapsed_time`）在**整段算子序列**上会低估（曾给出 396 µs / 1,899 GB/s，
  超过物理峰值）；整层测量必须用 `perf_counter + synchronize`，device event 只用于单算子。
- **字节账必须与实际读取的算子一致**：曾把 wq_b/wo_a/wo_b 计入字节但函数里并未调用，
  凭空造出 1,899 GB/s > 峰值；**峰值不可超越就是最强的自检信号**。

## 15. 带宽上限纠偏（2026-12-01 用户给出硬上限：VRAM 1.5 TB/s、RAM 720 GB/s）

`probe/bw_limits.py`（4 GiB 缓冲，远超任何 cache；GPU 侧两端 `synchronize`）：

| 测点 | 实测 | 用户给的硬上限 | 结论 |
|---|---:|---:|---|
| GPU HBM 读（4 GiB reduce） | **1,478 GB/s** | 1,500 | ✅ 98% |
| GPU GEMV M=1（1.07 GB 权重） | **1,316 GB/s** | 1,500 | ✅ 88% |
| 主机读（torch 全核） | **251 GB/s** | 720 | ⚠️ 单 socket/单进程可达值，未跑满整机 |
| 主机读（numpy 单线程） | 22.6 GB/s | — | 只作对照，**不能当主机上限** |

### 15.1 被推翻的旧数字

| 旧结论 | 为什么错 | 修正 |
|---|---|---|
| bf16 GEMV 达 **1,614 / 1,698 GB/s** | 同一份 84 MB 权重被反复读 ⇒ **命中 L2**，不是 HBM | 上限 1.5 TB/s；大权重（1.07 GB）实测 1,316 GB/s |
| 主机 **297 GB/s** | numpy 单线程 reduce | 全核 251 GB/s（仍未跑满 720，属进程/拓扑限制） |
| GPU/主机比 **4.69×** | 两侧都测错 | **实测 5.2×**（1,316 vs 251）；按硬上限 2.1× |

### 15.2 修正后的 decode 账（bs=1，真实字节 270 MB/层）

| 项 | 值 |
|---|---:|
| 每层字节（fp8 dense/shared + mxfp4 experts） | 270 MB |
| 带宽地板 @1.5 TB/s | **180 µs/层** |
| 40 层/步 | **7.2 ms** |
| 单流上限 | **~139 tok/s** |

热专家账也随之修正：GPU 每 pair（fp8 35.4 MB @1.5 TB/s）= **23.6 µs**，
主机每 pair（packed 17.7 MB @251 GB/s）= **70 µs** ⇒ **GPU 便宜约 3×**，前提比之前更成立。

### 15.3 方法教训（已并入 QA 台账 #459）

1. 任何带宽数字**先对照硬上限**，超限即判为"缓存命中/计时错误"，不得进结论；
2. GPU 计时必须两端 `synchronize`（异步 launch 会把计时缩成几十纳秒，曾算出 532 TB/s）；
3. 主机带宽必须多线程、大缓冲；单线程 numpy 只能作对照。

## 16. decode 路线决定：先用 bf16（2026-12-01 用户定）+ bs=4 专家并集实测

**用户口径**：prefill 的 bf16 GEMV 已接近跑满硬件，但 FP8 硬件峰值是 bf16 的 2×，
理想 FP8 等价算子仍可能显著提升；**microbench 若证明 bf16 更好，就先走 bf16 线**；
decode 阶段计算不是瓶颈（带宽才是）。

**我们的 microbench 证明**：现有 Triton block-32 FP8 GEMV 在真实层形状上慢 4.3×
（823 µs vs 3,381 µs/层，仅 `wq_b` 打平）⇒ **bd16 线先行**，FP8 留作内核项目
（验收判据：等效带宽 > 1.3 TB/s，即至少不输 bf16）。

### 16.1 bs=4 专家并集成本（`probe/decode_bs4_union_bench.py`，bf16，GPU2）

| 并集 U | 层字节 | 层耗时 | 实测带宽 | 步时 | **tok/s（bs=4）** |
|---:|---:|---:|---:|---:|---:|
| 6（完全重合） | 752.6 MB | 511.5 µs | **1,471 GB/s** | 20.5 ms | **196** |
| 12 | 1,177.3 MB | 809.5 µs | 1,454 GB/s | 32.4 ms | 124 |
| 18 | 1,602.0 MB | 1,106.4 µs | 1,448 GB/s | 44.3 ms | 90 |
| 24（完全不重合） | 2,026.6 MB | 1,417.4 µs | 1,430 GB/s | 56.7 ms | 71 |

三个结论（`实测`）：
1. **全部落在 1,430–1,471 GB/s = 1.5 TB/s 上限的 95–98%**：融合后的 bf16 路径已是硬件极限，
   没有"实现差"的余量可挖；
2. **耗时严格随字节线性**（U 从 6→24，字节 2.7×、时间 2.8×）⇒ 再次确认纯带宽受限；
3. bs=4 的现实收益：U≈15–18 ⇒ **90–105 tok/s**，相对基线 46.26 tok/s 约 **2×**；
   若换成 mxfp4 字节（½）且内核能跑满带宽 ⇒ **~180–210 tok/s**（这就是 FP8/4bit 内核对 2× 的意义）。

### 16.2 因此的实现顺序（bf16 线）

1. 把 GPU 侧 MoE 做成**融合的 grouped 计算**（每层一次 launch 组：wide GEMV + 专家 bmm + down）；
2. 热专家池用 bf16 常驻（单槽 70.8 MB bf16 → 16 槽/层 = 45 GiB，**不可行**）
   ⇒ bf16 常驻必须**降槽**（8 槽/层 ≈ 22.7 GiB）或对常驻部分用 fp8/mxfp4 存储+反量化；
3. bs=1 目标 43 →（融合后）~55；bs=4 目标 90–105；这两条都已在 microbench 里被量化。
