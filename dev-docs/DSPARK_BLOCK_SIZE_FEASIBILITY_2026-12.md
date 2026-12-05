# DSPARK `block_size=7` 可行性调研与 S5000 GPU 4 同口径实测（`3 / 5 / 7`）

- **日期**：2026-12-05
- **硬件与隔离**：S5000 **GPU 4**（`MTHREADS_VISIBLE_DEVICES=4`、`MUSA_VISIBLE_DEVICES=0`、NUMA 1；GPUs 0–3 未触碰）
- **模型与热表**：`/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017` + 1280 槽 1D-DP 均衡规划表 `ds41f_balanced_1280.json`（`DECODE_MAILBOX=0`、`HOT_EXPERTS_MAX_GPU=6:24`、`DSPARK_DRAFT_GPU_MOE=1`、`HOT_POOL_MXFP4=1`）
- **原始数据**：[`dev-docs/route_a_dspark_sweep_gpu4.json`](route_a_dspark_sweep_gpu4.json)（并对照 [`dev-docs/route_a_p2_ds41f_e2e_gpu4.json`](route_a_p2_ds41f_e2e_gpu4.json)）

---

## 1. 一句话结论 `[源码]` `[实测]` `[推断]`

- **软件与权重层面“能开”**：SGLang（`sglang-qsa`）默认常量 `DEFAULT_DSPARK_GAMMA = 7` 本来就是 `7`，`DeepseekV4ForCausalLMDSpark` 的 RoPE 与一阶位置无关 Markov Head 也支持超窗外推；即使 `DeepSeek-V4.1-Flash-1017` 的 `config.json` 原生 `"dspark_block_size": 5`，传入 `--speculative-dspark-block-size 7` 也只打一条非致命 mismatch warning 并可正常完成双图捕获与推理。`[源码]` `[实测]`
- **S5000 混合 MoE 硬件上“常规负载不建议开 7”**：在同口径 `bench_ds41f_p2_e2e.py` 英文生成负载上，将 `block_size` 从 `3 → 5 → 7`，单并发（`bs=1`）端到端速度从 **`20.54 tok/s`** 单调跌至 `18.42 tok/s` 再跌至 **`16.61 tok/s`**（相对 `block=3` 慢 **`-19.1%`**，甚至比关闭 DSPARK 的 `17.96 tok/s` 更慢 `-7.5%`）；4 并发（`bs=4`）从关闭 DSPARK 的 `44.46 tok/s` 跌至 `27.47 tok/s`，且可用 KV 池 `max_total_num_tokens` 从 `4,660,224` 收缩至 `2,766,336`（`-40.6%`）。`[实测]`
- **唯一正收益边界**：在极高可预测性的单并发结构化模板（`json_squares`）和代码补全（`code_sort`）测试中，`dspark=7` 分别跑出 **`47.08 tok/s`**（实测 `accept len=7.19` 突破 `block=5` 的 `6.00` 理论上限）和 **`34.01 tok/s`**（对比 `block=5` 为 `44.23 / 33.56 tok/s`）。`[实测]`

---

## 2. 源码与权重机制核查 `[源码]`

以下核查基于 S5000 实际运行的 `sglang-qsa` 运行时及仓库内混合 MoE/热池实现：

1. **为什么社区/他人常见 `dspark=7`**：
   - `sglang-qsa/python/sglang/srt/speculative/dspark_components/dspark_config.py:26` 硬编码常量 **`DEFAULT_DSPARK_GAMMA = 7`**；对于未写 `dspark_block_size` 或原生训练为 `gamma=7` 的权重（如 `DeepSeek-V4-Pro-DSpark`），SGLang 默认即为 `7`（`verify_num_draft_tokens = 8`）。`[源码]`
2. **`ds41f` 权重原生配置与覆盖行为**：
   - `/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/config.json` 配置为：`"dspark_block_size": 5`、`num_nextn_predict_layers: 3`、`dspark_markov_rank: 256`、`dspark_noise_token_id: 128799`、`dspark_target_layer_ids: [37, 38, 39]`、`dspark_n_routed_experts: 128`、`dspark_num_experts_per_tok: 3`。`[实测]`
   - 当显式传 `--speculative-dspark-block-size 7` 时，`speculative_hook.py:829-864` 允许任意正整数并通过 `resolve_runtime_config`（`dspark_config.py:134-143`）以 CLI 覆盖 checkpoint 默认值，仅记录 `WARNING: DSpark gamma mismatch: using gamma=7 (from speculative_num_draft_tokens=8) but draft config block_size=5.`。`[源码]` `[实测]`
3. **草稿架构外推性与注意力后端限制**：
   - `DeepseekV4ForCausalLMDSpark`（`sglang-qsa/python/sglang/srt/models/deepseek_v4_dspark.py`）对 draft query token 使用标准 RoPE，Markov Head 通过 rank=256 低秩双线性分解逐 step 循环递推（`dspark_draft.py:280-296`），**没有写死长度为 5 的绝对 block 位置表**；Verify 窗口 Triton kernel（`dspark_verify_window.py`、`dspark_accept.py`、`dspark_schedule.py`）均按任意 `gamma` 参数化。`[源码]`
4. **S5000 混合 MoE 热专家池的两个显式阈值约束**：
   - **单步总行数上限 `HOT_EXPERTS_MAX_T = 32`**（[`tools/qfnmx_cpu_moe.py`](../tools/qfnmx_cpu_moe.py#L3140)）与草稿全常驻热池边界 `T <= 32`、暂存上限 `max_p=192, max_t=32`（[`tools/qfnmx_cpu_moe.py`](../tools/qfnmx_cpu_moe.py#L3556-L3582)）：在 `dspark=7`（`verify_num_draft_tokens=8`）下，`bs=1..4` 对应的验证总行数分别为 `T=8, 16, 24, 32`（`P = T×6 = 48..192`），恰好贴满阈值；一旦 `bs >= 5`（`T >= 40`），目标端与草稿端 GPU MoE 将整体失效退回纯 CPU。`[源码]`
   - **每层 GPU 热专家计算配额 `HOT_EXPERTS_MAX_GPU = "6:24"`**（[`tools/qfnmx_cpu_moe.py`](../tools/qfnmx_cpu_moe.py#L3167-L3177)）：当 `T == 1` 时上限为 `6`，**当 `T > 1`（包含全部 DSPARK verify 与草稿步）时上限锁死为每层最多 `24` 个 `(token, expert)` 对**。`[源码]`

---

## 3. S5000 GPU 4 同口径端到端对比数据 `[实测]`

全部四组对比在相同容器镜像、相同 1D-DP 1280 槽均衡表（`ds41f_balanced_1280.json`）、相同 S5000 GPU 4 上测得（`runC`、`runD` 取自 [`dev-docs/route_a_p2_ds41f_e2e_gpu4.json`](route_a_p2_ds41f_e2e_gpu4.json)，`runE`、`runF` 为 2026-12-05 同套脚本实测）：

| 实验组 | 配置摘要 | 英文 `bs=1` 中位（各轮 `tok/s`） | `bs=4` 汇总中位（各轮 `tok/s`） | 稳态 `accept len`（英文 `bs=1` / `bs=4`） | 代码 `code_sort`（160 tok） | JSON `json_squares`（160 tok） | `[hot-stats]` 累积命中率（`bs=1` 末 → `bs=4` 末） | 可用 KV 容量（`avail mem`） |
|---|---|---:|---:|---|---:|---:|---|---|
| **Run C**（基线最优多并发） | 非 DSPARK（`T=1`） | `17.96 tok/s` / `55.68 ms`<br>(`18.14 / 17.96 / 17.90`) | **`44.46 tok/s`**<br>(`42.83 / 45.85 / 44.46`) | `-` | `-` | `-` | `43.1%` | - |
| **Run D**（峰值 DSPARK） | **`block=3`**（`verify=4`） | **`20.54 tok/s` / `48.68 ms`**<br>(`20.54 / 20.38 / 20.55`) | `33.68 tok/s`<br>(`33.68 / 33.60 / 39.12`) | `1.88–2.44` / `1.82–2.37` | `-` | `-` | `41.7%` → `29.4%` | `4,660,224`<br>(`18.02 GB`) |
| **Run E**（模型原生） | `block=5`（`verify=6`） | `18.42 tok/s` / `54.30 ms`<br>(`18.33 / 18.42 / 18.76`) | `34.82 tok/s`<br>(`31.83 / 34.82 / 36.83`) | `2.00–2.38` / `2.27–2.94` | `33.56 tok/s`<br>(`4.768 s`, `sha=822d7d29e7`) | `44.23 tok/s`<br>(`3.618 s`, `accept=6.00` 顶格) | `40.7%` → `24.3%` | `3,720,960`<br>(`17.96 GB`) |
| **Run F**（外推 `7`） | `block=7`（`verify=8`） | `16.61 tok/s` / `60.22 ms`<br>(`16.35 / 16.61 / 16.79`) | `27.47 tok/s`<br>(`27.47 / 28.15 / 27.15`) | `2.00–2.38` / `2.03–2.50` | **`34.01 tok/s`**<br>(`4.704 s`, `sha=11b8ed91f1`) | **`47.08 tok/s`**<br>(`3.398 s`, `accept=7.19, rate=0.88`) | `36.4%` → `20.1%` | `2,766,336`<br>(`17.83 GB`) |

### 一致性与输出正确性核查 `[实测]`
- **英文基准（`bench_ds41f_p2_e2e.py`, `temperature=0`）**：`Run D`（`block=3`）、`Run E`（`block=5`）与 `Run F`（`block=7`）三轮 `bs=1` 均输出 **完全相同的 SHA-1（`2a7e54b077836c4b`）**，语义与 `Run A/C` 一致。
- **高可预测性探针（`probe_code_accept.py`, `max_tokens=160`）**：
  - `json_squares`：Run E 与 Run F **逐字节一致**（`sha256_10=4127e1deaf`），但 `block=7` 窗口将稳态 `accept len` 从 `block=5` 的上限 `6.00`（`accept rate = 1.00`）推进到 **`7.19`**（`accept rate = 0.88`），速度提升 `+6.4%`。
  - `code_sort`：Run E（`low, high` 变量名，33.56 tok/s）与 Run F（`left, right` 变量名，34.01 tok/s）均为完整正确的 Python 二分查找实现，受浮点归约顺序差异分支而略有变化，期间 log 记录到 `accept len=5.75`。

---

## 4. 为什么 S5000 上常规文本开 `dspark=7` 会倒退 `-19.1%`？`[源码]` `[实测]` `[推断]`

1. **普通自然语言上第 4~7 个草稿位几乎没有边际命中收益** `[实测]`：
   在通用英文说明题上，窗口从 `3 → 5 → 7`（每步多验证 2~4 个 token），稳态 `accept len` 始终停在 **`2.00–2.44`**（`bs=1`）区间。净产出分母几乎没涨，分步验证工作量却线性倍增。
2. **混合 CPU+GPU MoE 的 verify 放大效应与纯 GPU 架构截然不同** `[实测]` `[推断]`：
   结合 [`dev-docs/DECODE_P1_FINDINGS_2026-11-30.md`](DECODE_P1_FINDINGS_2026-11-30.md#L355-L387) 的逐层拆解，S5000 每次 target verify 需要让 40 层注意力/稠密投影与未命中热池的 CPU `xiaotu_moe` 真正计算 `T=4 → 6 → 8`（`bs=4` 时 `16 → 24 → 32`）行矩阵；而在全卡纯 GPU（如 H200/B200 TP4/8）上，GEMV/小矩阵乘处于内存带宽受限区，`T=4` 到 `T=8` 单步耗时增幅极小，因此纯 GPU 场景下更容易靠长尾少量命中覆盖验证代价。
3. **`HOT_EXPERTS_MAX_GPU=6:24` 对大验证窗口的硬截断** `[源码]` `[实测]`：
   由于 `T > 1` 统一走 `24` 对上限：
   - `dspark=3, bs=1`（`T=4, P=24`）**永不触顶**，热池累积命中率达 **`41.7%`**；
   - `dspark=7, bs=1`（`T=8, P=48`）日志频繁触及 `gpu_pairs_last=24`，热池累积命中率跌至 **`36.4%`**；
   - `dspark=7, bs=4`（`T=32, P=192`）时 `24/192` 仅剩 **12.5% 理论上限**，实测累积命中率被压至 **`20.1%`**（将 87.5% 的路由对压回 CPU AVX512），吞吐跌至 `27.47 tok/s`（相对无 DSPARK 的 `44.46 tok/s` 慢 `-38.2%`）。
4. **KV 池容量大幅缩水** `[实测]`：
   `--mem-fraction-static 0.35` 下，随着 verify 图 capture 显存/工作区和草稿激活需求增加，可用 KV 容量从 `4,660,224`（`b=3`）降至 `3,720,960`（`b=5`），再到 `2,766,336`（`b=7`，减少 `40.6%`）。

---

## 5. 选型建议与复现入口

| 业务场景 | 推荐 `block_size` | 依据 |
|---|---|---|
| **S5000 `ds41f` 单并发通用延迟优先** | **`block_size = 3`**（Run D） | `20.54 tok/s`（`48.68 ms/tok`），较 `b=5` 快 `+11.5%`、较 `b=7` 快 `+23.7%`，且不触发 `bs=1` `24` 对 GPU 截断 |
| **S5000 `ds41f` 多并发（`bs >= 4`）吞吐优先** | **关闭 DSPARK**（Run C） | `44.46 tok/s`（稳态峰值 `58.39 tok/s`），不受 `HOT_EXPERTS_MAX_GPU=6:24` 与 verify `4×/6×/8×` 放大拖累 |
| **纯单并发高可预测模板/JSON/代码流（不在意 `-40%` KV）** | 可考虑 **`block_size = 7`**（或原生 `5`） | `json_squares` 实测 `accept len=7.19`、`47.08 tok/s` |
| **全卡纯 GPU（非 CPU 混合 MoE，TP>=4）** | 可开 **`block_size = 5..7`**（按模型原生/并发自适应） | 纯 GPU 小 `T` verify 处于带宽受限区，`T=8` 验证摊薄收益优于 CPU 混合部署（对照 [`A100_DEPLOY_AND_PERF_REPORT.md`](A100_DEPLOY_AND_PERF_REPORT.md)） |

- **远端复现脚本与日志**（`musa` 节点）：`/home/mccuseradmin/s5000/probe/route_a_p2_e2e/{launch_dspark_block.sh, serve_inner_dspark_var.sh, probe_code_accept.py, ds41f_runE_dspark5.log, ds41f_runF_dspark7.log, runE_dspark5.json, runF_dspark7.json, code_runE_dspark5.json, code_runF_dspark7.json}`。
