# Route A Phase 4 实测报告：S5000 Regime A 融合 LSA+mHC 验证、ROI 裁决与遗留候选评估（2026-12-05）

> 分支：`feat/route-a`（基于 `v0.2.0` `08d099c`）  
> 硬件范围：仅在 S5000（`musa`）使用空闲 **GPU 4–7** 临时 `--rm` 容器（`MTHREADS_VISIBLE_DEVICES=4,5,6,7`，`MUSA_VISIBLE_DEVICES=0,1,2,3`，NUMA 1）；**全程未触碰 GPU 0–3（`qfn-tp4-serve`）、未修改线上 `/home/mccuseradmin/s5000/musa52_so/libqfnmx_lsa_ar.so`、亦未触碰 A100**。  
> 证据标注约定：`[实测]` 为真实命令行/GPU 输出；`[源码]` 为读取或编写代码；`[推断]` 为基于实测数据的机制分析。

---

## 1. 架构设计与护栏实现 `[源码]`

在严格保持 [`probe/qfnmx_lsa_ar.mu`](../probe/qfnmx_lsa_ar.mu) 原有 Regime A/B/C（`GRID_A=2`、`GRID_B=8`、`grid_c<=64`、`barriers 0..147`、`qfnmx_lsa_allreduce_bf16`）**零改动**的前提下，新增独立缓冲槽位与独立 MCCL LSA 栅栏区间的 Regime F1/F2（`M=1,2`，`hs=2560`，`hc=4`，`grid=(M,)`，`block=320` = 10 个 warp 精确映射 `2560 BF16 = 320 uint4`）：

1. **新增导出 C ABI（[`probe/qfnmx_lsa_ar.mu`](../probe/qfnmx_lsa_ar.mu)）**：
   - `qfnmx_lsa_fused_hc_max_m()` -> 返回 `2`
   - `qfnmx_lsa_allreduce_hc_combine_bf16(...)`（2-way：1-shot LSA Push AllReduce + mHC Inject-Combine，可选同步写 `out_ar`）
   - `qfnmx_lsa_allreduce_hc_combine_norm_bf16(...)`（3-way：额外在寄存器/共享内存融合下一阶段 `GroupedGemmaRMSNorm`）
2. **三种机制消融标志（`flags`）**：
   - `flags=0`（默认安全融合）：Phase 1 MTLink posted push -> 显式 `__threadfence_system()` -> `bar.arrive(...)` -> **在到达等待窗口内并发执行 `[M, 10240] @ [10240, 4]` 门控投影与 `2*sigmoid(s/4)`** -> `bar.wait(...)` -> Phase 3 寄存器本地累加 + `fmaf` 残差合并（+ 可选 Norm）。
   - `flags=1`（顺序对照）：`bar.sync(...)` 完成后再算门控（剥离 split-phase 掩盖收益）。
   - `flags=2`（去 system fence 对照）：保留 split-phase 重叠但省略 `__threadfence_system()`（定量分离 MP31 `__threadfence_system()` 物理代价）。
3. **严格门控与可独立开关 Python 封装（[`tools/qfnmx_lsa_fused.py`](../tools/qfnmx_lsa_fused.py)）**：
   - `QFNMX_FUSED_MHC_LSA` **默认 `"0"`**；
   - 仅放行 `M in (1, 2)`、`hs == 2560`、`hc == 4`、BF16 连续张量、`in_ptr`/`out_ar_ptr` 按 256B 对齐、其余指针按 16B 对齐；其余任何形状或对齐不满足即返回 `-2` 触发原有未融合路径回退。

---

## 2. S5000 GPU 4–7 四卡全量正确性验证 `[实测]`

在 `musa` 上仅绑定 GPU 4–7 编译 `/home/mccuseradmin/s5000/probe/route_a_p4/libqfnmx_lsa_ar_p4.so`，并执行 4 卡多进程基准 [`probe/bench_lsa_hc_fused_mp.py`](../probe/bench_lsa_hc_fused_mp.py)（使用 `gloo` 宿主同步以防 `MCCL_GRAPH_MIXING_SUPPORT=0` 干扰，4 进程全程 `24 s` 完成，退出码 `[0, 0, 0, 0]`，`ALL_TESTS_PASSED=True`，结果见 [`dev-docs/route_a_p4_lsa_fused_gpu47.json`](route_a_p4_lsa_fused_gpu47.json)）：

| 验证套件 | 覆盖范围 | 实测结果 |
|---|---|---|
| Suite 1：ABI 负例护栏 | `M=0`, `M=3`, `hs=2048`, `hc=2`, `flags=3`, `in_ptr+16B` | **6/6 返回 `-2`** |
| Suite 2：Regime A/B/C 零回归 | `5120B, 10240B, 20480B, 65536B, 245760B` 及奇尾 `5146B, 65550B` | **7/7 PASS**，`max_abs=0.003906`，`min_cos >= 0.9999963`，`differ=True` |
| Suite 3：2-Way Fused 全场景 | `M=1,2 × flags=0,1,2` 双向输出(`out`+`ar`) + `200` 轮原地交替压力(`out==residual`) + `Graph-98` 双输入重放 | **全部 PASS**，`0` 卡死，`max_abs=0.003906`，`min_cos >= 0.9999985`，`differ=True` |
| Suite 4：3-Way Fused（含 Norm） | `M=1,2 × flags=0`（`comb`+`normed`）+ `200` 轮压力 + `Graph-98` 双输入重放 | **全部 PASS**，`0` 卡死，`max_abs <= 0.003906`，`min_cos >= 1.0000001`，`differ=True` |

---

## 3. Graph-98 端到端对比延迟与机制拆解 `[实测]`

在 4 卡（GPU 4–7）单一 `MUSAGraph` 内捕获 `98` 步（模拟 Qwen3.8-Flash-Next TP=4 48 层 `48×Attn + 48×MoE + 2` 次末端 AllReduce/Combine，10 次预热 + 120 次采样，报告 `4` 卡最大值之中位数 `rank_max_med`，覆盖单权重 `hot_cache` 与 48 层权重轮换 `cold_48layer`）：

### 3.1 纯 LSA 零回归基线（`hot_cache`，`qfnmx_lsa_allreduce_bf16`）
| 批大小 / Regime | `rank_max_med` (`us/call`) | `min / p95` (`us/call`) | `Graph-98` 总耗时 (`ms`) |
|---|---:|---:|---:|
| `M=1`（`5,120 B`, Regime A `G=2`） | `13.803` | `13.480 / 14.048` | `1.3527` |
| `M=2`（`10,240 B`, Regime A `G=2`） | `19.771` | `19.573 / 20.068` | `1.9375` |
| `M=4`（`20,480 B`, Regime B `G=8`） | `15.541` | `15.386 / 15.739` | `1.5230` |
| `M=8`（`40,960 B`, Regime B `G=8`） | `22.226` | `22.001 / 22.529` | `2.1782` |

### 3.2 Regime A（`M=1, 2`）融合 vs 未融合对照表
| 实现方案 | `M=1` Hot (`us`) | `M=1` Cold-48L (`us`) | `M=2` Hot (`us`) | `M=2` Cold-48L (`us`) |
|---|---:|---:|---:|---:|
| `hc_combine_only`（`libmp31_hc_fused.so`） | `8.171` | — | `8.343` | — |
| **`unfused_2way`（`LSA + mp31_hc_inject_combine_run`）** | **`20.648`** | **`20.712`** | `27.023` | `27.024` |
| `fused_2way_f0`（Split-Overlap + `__threadfence_system()`） | `26.910` (`+6.262`) | `27.074` | `27.794` (`+0.771`) | `27.730` |
| `fused_2way_f1`（Sync 后再算门控 + `__threadfence_system()`） | `27.802` | — | `28.669` | — |
| **`fused_2way_f2`（Split-Overlap，无 `__threadfence_system()`）** | `21.094` (`+0.446`) | — | **`21.128`** (**`-5.895` / `1.28×`**) | — |
| **`unfused_3way_sgl`（`LSA + mp31_hc + grouped_gemma_rmsnorm`）** | **`26.513`** | — | **`32.869`** | — |
| `unfused_3way_torch`（PyTorch 参考 Norm） | `50.064` | — | `59.464` | — |
| `fused_3way_f0`（3-Way + Split-Overlap + `__threadfence_system()`） | `32.949` (`+6.436`) | `33.006` | `34.313` (`+1.444`) | `34.132` |

### 3.3 实测根因拆解 `[实测]` `[推断]`
1. **Split-phase 重叠确实有效但收益有限（`-0.88~0.89 us/call`）**：`f0` 相对 `f1` 在 `M=1`/`M=2` 分别快 `0.892 us` 与 `0.875 us`。
2. **`__threadfence_system()` 在 `G=1..2` 下单次开销高达 `+5.82~6.67 us/call`**：对比 `f0` 与 `f2`，`M=1` 相差 **`5.816 us`**、`M=2` 相差 **`6.666 us`**。带硬件显式 system fence 的 `flags=0` 仅这一项开销就超过甚至数倍于原本约 `~1.6–2.0 us` 的内核启动间隙（Phase 0 实测 `MUSA Graph` 内均摊 `1.56–2.06 us/kernel`）。
3. **即便去掉显式 `__threadfence_system()`（`flags=2`），`bs=1`（`M=1`）仍未打赢未融合基线**：`fused_2way_f2_M1` 为 `21.094 us` vs `unfused_2way_M1` `20.648 us`（`+0.446 us`）。原因在于 `M=1` 融合核仅有 `G=1` 个 CTA（1 个 MP 串行承担 MTLink Push + `80 KB` `w_inj` 读取 + 4 路 `residual` 读写），而未融合的 `LSA(G=2) + mp31_hc(G=1, 512T)` 在 MP31 上对小批通信与 80 KB 访存拆分反而调度更充分。仅在 `M=2` 且省略 `__threadfence_system()`（依赖于 `mcclLsaBarrierSession` release 隐式刷出语义，尚未获厂商文档明确承诺）时，`fused_2way_f2_M2` 取得 `21.128 vs 27.023 us`（`-5.895 us` / `1.28×`）。
4. **意外高价值副产物（Regime A→B 阈值窗口）**：`lsa_only_M2`（`10,240 B`, `G=2`）实测 `19.771 us`，反而明显慢于使用 `G=8` 的 `lsa_only_M4`（`20,480 B`, `15.541 us`），相差 `4.23 us/AR`。不改融合核、仅调整现有 `qfnmx_lsa_allreduce_bf16` 的 `G=2 -> G=8` 切换阈值比复杂融合更直接且风险更低。

---

## 4. Phase 4 Honest ROI Gate 裁决与其余候选项定量评估

### 4.1 融合内核 ROI Gate 裁决：**NO-GO（不接入 SGLang 主运行路径）** `[实测]`
- 按计划 Gate 准则：仅当融合方案在 **4 卡 Graph-98 实测净胜未融合基线且保持完备硬件排序保证** 时，才允许接入 `sglang/srt/layers/hyperconnection.py` 与 `parallel_state.py`。
- 实测在严格显式 `__threadfence_system()`（`flags=0`）下，`M=1` 回归 `+6.26 us/call`（98 步慢 `+0.61 ms`）、`M=2` 回归 `+0.77 us/call`；即便 `flags=2` 依赖隐式屏障排序，主 decode 场景 `bs=1`（`21.094 us` vs `20.648 us`）亦无净收益。
- 因此，**不向 SGLang 核心热路径注入该无净收益分支**；保留 [`probe/qfnmx_lsa_ar.mu`](../probe/qfnmx_lsa_ar.mu)、[`tools/qfnmx_lsa_fused.py`](../tools/qfnmx_lsa_fused.py)（默认 `QFNMX_FUSED_MHC_LSA="0"`）与 [`probe/bench_lsa_hc_fused_mp.py`](../probe/bench_lsa_hc_fused_mp.py) 作为可复现实验底座与护栏对照。

### 4.2 Phase 4 其余候选项 ROI 裁决（基于 Phase 0–4 `[实测]` 数据）

| 候选项 | 移植来源参考 | 基于本项目实测数据的定量裁决 | 结论 |
|---|---|---|---|
| **Speculative / MTP 图巩固** | `hyperflare-recipes` | Phase 0 `[实测]` S5000 MUSA Graph 启动固定地板 `~140–149 us`、图内每核均摊仅 `~1.56–2.06 us`。`qfn-tp4-serve` 已落地 `qfn_tp2_mtp_adaptive`（自适应 MTP=0/1）。进一步零散合并几个小核仅省个位数微秒，远不如避免多图切换本身（整图断点一次代价即 `140+ us`）。 | **条件保留 / 不做碎片小合并**（仅在能消除整段额外图重放时立项） |
| **CSF（1-bit 尺度压缩）** | `hyperflare-recipes/86kd` | S5000 `qfn-mxfp4` 通过 `libmp31_mxfp4_moe_v4.so` 原生消化 **E8M0 block-32** 硬件缩放格式；decode `bs=1..4` 本身受内核延迟/同步墙而非 E8M0 scale 带宽限制（`w13/w2` scale 相对 `4-bit` 权重占比 `<= 1/16`），强行加位解包反而增大小批 ALU/寄存器压力。 | **NO-GO on MP31**（仅若未来 A100/Blackwell NVFP4 需要再重估） |
| **DRAM KV Offload** | `hyperflare-inference` | S5000 TP=4 拥有 `320 GiB` HBM（单卡 `80 GiB`），远超 `qfn-mxfp4` 权重+KV 需求；M1000 `30.06 GiB` 统一内存已由 Phase 3 **4 KiB NVMe 专家换页** 将 `Qwen4-35B-A3B-NVFP4` 推至 **`32,768` 上下文**（基线 `8x`），且推理期仍剩余 `9,156 MiB` 可用内存、**`Swap Δ = 0 MiB`**，短期无 KV Offload 刚需。 | **NO-GO（当前无需引入复杂 KV 换出路径）** |

---

## 5. 收尾检查与回滚状态 `[实测]`

- S5000 检查：`/home/mccuseradmin/s5000/musa52_so/libqfnmx_lsa_ar.so` 完整未动（`75,440 B`, `Dec 3 21:34`）；GPU 4–7 显存 `0 MiB` / `0%` 利用率；临时 `--rm` 容器已自动销毁；GPU 0–3 在线服务正常。
- 回滚开关：`QFNMX_FUSED_MHC_LSA` 默认 `"0"`；且主服务/运行路径未被修改，可随时直接关闭或忽略实验 `.so`。
