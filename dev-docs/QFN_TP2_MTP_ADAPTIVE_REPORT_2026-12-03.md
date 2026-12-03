# QFN-MXFP4 TP=2 MTP 性能优化、FP8 IMA 修复与并发自适应策略报告（2026-12-03）

- **模型**：`/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`（TP=2，GPU0–1 常驻，MUSA 5.2 + MCCL 2.4.0）
- **基线环境**：容器 `sgl52run`，分支目录 `/h/sgl-musa-0516`
- **关键产成品**：
  - BS 自适应配置：[`tools/qfn_tp2_adaptive_mtp.json`](../tools/qfn_tp2_adaptive_mtp.json)（容器内 `/h/qfn_tp2_adaptive_mtp.json`）
  - 锁定启动脚本：[`tools/run52_qfn_w4_tp2_mtp_adaptive.sh`](../tools/run52_qfn_w4_tp2_mtp_adaptive.sh)（容器内 `/h/run52_qfn_w4_tp2_mtp_adaptive.sh`）

---

## 1. TP=2 + MTP 瓶颈拆解与核心修复

前期 TP=2 + MTP（`steps=3, draft=4`）基线（Milestone E）在 `4096+128` 仅得 **`43.15 tok/s`**（相对非 MTP 基线 W3 的 `36.85 tok/s` 仅快 `+17.1%`），且在连续运行「正确性回归 + 4K 压测」时，于 `bench 4096+128` 的 `run1` 必然触发 `illegal memory access`。本轮定位并修复以下瓶颈与缺陷：

1. **Triton FP8 `num_stages=3` 页边界非法访存（Layer 2 IMA 根因）**：
   - `sglang/kernels/ops/quantization/fp8_kernel.py:1461`（`w8a8_block_fp8_matmul_triton`）在 MUSA 上未命中调优 JSON，回落默认配置 `num_stages=3`。MUSA 后端上 Triton FP8 `tl.dot` 在 `num_stages >= 2/3` 时会因流水线预取越过页边界而偶发/条件性报 `illegal memory access`（`MUSA_LAUNCH_BLOCKING=1` 下定位于 Layer 2 `linear_attn -> out_proj`）。
   - 修复：MUSA 上 `fp8_kernel.py` 默认与上限强制收敛至 **`num_stages=1`**（实测 `num_stages=2` 在该路径仍复现一次，按回退策略锁定 `1`；`fp8_utils.py:2202` `triton_scaled_mm` 收敛为 `num_stages=2`）。修复后连续跑完 `ruler + semgate + cmp_truth + 4096+128 (×6) + 16384+1 (×6) + bench_bs` 全流程 **0 崩溃**，且 `cmp_truth` 精度误差 **`0.00000`**。
2. **MUSA Overlap Scheduler 缺少 WAR 栅栏（`scheduler.py`）**：
   - `scheduler.py:1498` 原为 `is_cuda() or SGLANG_ENABLE_WAR_BARRIER`，在 MUSA 上未启用 overlap Write-After-Read 栅栏；新增 `is_musa()` 并于启动脚本启用 `SGLANG_ENABLE_WAR_BARRIER=1` 与 `SGLANG_FORCE_COARSE_WAR_BARRIER=1`。
3. **Verify 阶段多关键算子与图化优化（Milestone E → E3，`43.15 → 52.41 tok/s`）**：
   - **Multi-row QSA Split-K（`qfnmx_triton.py`, `qwen_sparse_attn_backend.py`）**：新增 `_packed_split_rows_kernel` 将 `QFNMX_QSA_PACK=1` 从 `M=1` 扩展至 `1 <= M <= 32`（`QFNMX_QSA_PACK_MAXM=32`）；1-bit A/B 验证单这项改动使 `4096+128` warmup decode 从 `42.45 tok/s` 升至 `53.02–54.10 tok/s`，4K 稳态 verify 中 QSA packed decode 12 层合计降至 `3.502 ms`（`avg=291.82 us`），替换原 `_sparse_gqa_chunk_prefill`。
   - **GDN Warps=8（`fused_sigmoid_gating_recurrent.py`）**：GPU2 实测 36 层 `B=1, T=4` 从 `warps=1` 的 `10.525 ms` 降至 `warps=8` 的 `1.161 ms`（`9.06×`，数值相对误差 `o_rel <= 3.55e-5`）。
   - **Draft-Extend MUSA Graph（`eagle_draft_extend_cuda_graph_runner.py`）**：开启 `QFNMX_QSA_EXTEND_GRAPH=1`（`extend` 由 `10.5–12.95 ms` 降至 `4.8–5.3 ms`）。
   - **FP8 GEMV `M<=4` & Chunked QSA Top-K `M<=8`**：`mp31_fp8_gemv.mu` 支持 `QFNMX_FP8_GEMV_MAXM=4`（verify `96x` 共 `4.548 ms`），`qfnmx_topk.py` 支持 `1<=M<=8`（4K `_topk_rows_kernel` `12x` 共 `0.749 ms`）。

---

## 2. 优化前后总表（W3 vs Milestone E vs Milestone E3 vs Adaptive MTP）

| 指标 | W3（TP=2 非 MTP） | Milestone E（修复前 MTP `steps=3`） | Milestone E3（修复后 MTP `steps=3`） | Adaptive MTP（锁定策略 `3→1→0`） |
|---|---:|---:|---:|---:|
| `ruler` (`C1/C2/C3`) | PASS (`0.0`) | PASS (`0.0`) | **PASS (`0.0`)** | **PASS (`0.0`，含 `bs=48/64` 回切复验)** |
| `semgate`（真实源码续写） | PASS | PASS | **PASS** | **PASS** |
| `cmp_truth` vs W3 (`mean/max diff`) | ref | `0.00000 / 0.00000` | **`0.00000 / 0.00000`** | **`0.00000 / 0.00000`** |
| `PPL` (`n=511`) | `2.0467` | `2.0467` | **`2.0467`** | **`2.0467`** |
| `bench 4096+128` Decode (`tok/s`) | `36.85` | `43.15` | **`52.41`** (`+21.5% vs E`, `+42.2% vs W3`) | **`51.71`**（2轮冒烟均值 `53.08`） |
| `bench 4096+128` Prefill (`tok/s`) | `3562.4` | `3264.5` | `3426.7` | **`3452.0`** |
| `bench 16384+1` Prefill (`tok/s`) | `3896.6` | `3603.3` | `3683.5` | **`3819.7`** |
| `bench_bs --n 512` `bs=1` (`total/pure`) | `36.4 / 39.8` | `40.6 / 40.6` | **`52.5 / 115.4`** | `46.4 / 66.2` |
| `bench_bs --n 512` `bs=4` (`total/pure`) | `76.8 / 83.0` | `81.1 / 146.0` | **`85.9 / 129.3`** | `83.6 / 157.1` |
| `bench_bs --n 512` `bs=8` (`total/pure`) | `121.6 / 136.8` | `121.2 / 111.2` | **`142.1 / 165.0`** | **`143.6 / 187.1`** |
| 日志错误 / QSA Fallback | `0 / 0` | `0 / 0` | **`0 / 0`**（`graph=100%`） | **`0 / 0`**（`graph=100%`） |

> 注：Adaptive MTP 启动时因 `--speculative-adaptive` 会关闭 `index_share_for_mtp_iteration`，单流 `4096+128` 裁剪均值与固定 `steps=3` 基本持平（`51.71 vs 52.41 tok/s`，差距仅 `1.3%`）。

---

## 3. BS × MTP (`non-MTP, steps=1, 2, 3`) 全并发交叉点扫描

全部对比均开启相同优化环境变量（`QSA_PACK=1 (MAXM=32)`、`GDN_WARPS=8`、`FP8_GEMV_MAXM=4`、`QSA_EXTEND_GRAPH=1`、`WAR_BARRIER=1`、`fp8 num_stages=1`）。
- 端到端压测采用 `bench_bs.py`（`new=128, base=64`）；稳态纯解码采用服务日志逐批统计的 `eff_tps = bs * mean_accept_len / median_step_ms`（剔除 step-0/排空异常点），`be_al_m1 = median_step_ms(mtp1) / median_step_ms(nonmtp)` 表示 `steps=1` 盈亏平衡所需的平均接受长度。

### 3.1 短上下文 `n=512`（`ids_src.json`）

| bs | non-MTP `total/pure` (`eff`) | MTP `steps=1` `total/pure` (`eff`, `al`) | MTP `steps=2` `total/pure` (`eff`, `al`) | MTP `steps=3` `total/pure` (`eff`, `al`) | 最优档位（`eff` 相对 non-MTP） | `be_al_m1` |
|---:|---:|---:|---:|---:|---|---:|
| `1` | `34.9 / 37.1` (`39.7`) | `41.6 / 46.3` (`47.3`, `1.72`) | `44.4 / 50.0` (`52.3`, `2.21`) | **`51.7 / 105.5`** (`56.8`, `2.71`) | **`steps=3`** (`+43.0%`) | `1.45` |
| `2` | `55.1 / 58.7` (`62.7`) | `67.0 / 87.2` (`81.0`, `1.76`) | `64.0 / 70.3` (`83.9`, `2.30`) | **`79.5 / 98.8`** (`102.8`, `3.14`) | **`steps=3`** (`+63.9%`) | `1.36` |
| `4` | `89.8 / 100.1` (`99.9`) | **`105.7 / 133.0`** (`126.8`, `1.78`) | `73.0 / 86.3` (`80.9`, `1.63`) | `86.2 / 128.5` (`93.3`, `2.12`) | `steps=1` (`+26.9%`；`M>8` 使 `2/3` 抖动) | `1.41` |
| `8` | `133.1 / 152.5` (`151.7`) | `134.2 / 179.5` (`165.4`, `1.69`) | `130.2 / 203.7` (`158.6`, `2.05`) | **`149.3 / 200.4`** (`193.3`, `2.95`) | **`steps=3`** (`+27.5%`) | `1.55` |
| `12` | `141.5 / 154.9` (`164.7`) | `139.9 / 167.6` (`186.5`, `1.52`) | `137.0 / 161.4` (`170.5`, `2.01`) | `143.8 / 190.3` (`171.1`, `2.21`) | `steps=1/3` 临界点 (`+13.2% / +3.9%`) | `1.34` |
| `16` | `171.0 / 190.3` (`203.2`) | **`191.3 / 220.7`** (`254.2`, `1.80`) | `181.3 / 223.3` (`235.6`, `2.12`) | `156.0 / 184.0` (`194.4`, `2.10`) | **`steps=1`** (`+25.1%`；**`steps=3` 转负 `-4.3%`**) | `1.44` |
| `24` | `210.0 / 248.1` (`255.6`) | **`235.0 / 273.2`** (`317.8`, `1.80`) | `216.6 / 285.9` (`285.6`, `2.07`) | `201.1 / 261.5` (`270.4`, `2.17`) | **`steps=1`** (`+24.3%`；`steps=3` 端到端 `-4.2%`) | `1.45` |
| `32` | `265.9 / 307.0` (`356.5`) | `265.4 / 300.7` (`389.2`, `1.78`) | — | — | 端到端持平（`eff +9.2%`, `be_al=1.63`） | `1.63` |
| `40` | `268.6 / 340.2` (`336.2`) | `318.5 / 435.8` (`454.6`, `1.80`) | — | — | `steps=1` (`+35.2%`) | `1.33` |
| `44` | `284.2 / 353.3` (`364.7`) | `302.6 / 397.7` (`445.3`, `1.75`) | — | — | `steps=1` (`+22.1%`) | `1.44` |
| `48` | `285.2 / 331.5` (`370.0`) | `340.4 / 484.4` (`481.0`, `1.79`) | — | — | `steps=1`（高 accept 代码仍正；见 4K 转折） | `1.37` |
| `64` | `333.1 / 412.6` (`466.1`) | `381.0 / 513.2` (`570.1`, `1.78`) | — | — | `steps=1` (`+22.3%`) | `1.46` |
| `80` | `379.4 / 514.9` (`528.6`) | `401.6 / 550.7` (`637.8`, `1.78`) | — | — | `steps=1` 端到端仅剩 **`+5.9%`**（`25.5s vs 27.0s`） | `1.47` |

### 3.2 长上下文 `n=4096`（`/h/ids_20k.json`）

| bs | non-MTP `total/pure` (`eff`) | MTP `steps=1` `total/pure` (`eff`, `al`) | MTP `steps=2` `total/pure` (`eff`, `al`) | MTP `steps=3` `total/pure` (`eff`, `al`) | 最优档位（`eff` 相对 non-MTP） | `be_al_m1` |
|---:|---:|---:|---:|---:|---|---:|
| `1` | `27.6 / 37.1` (`36.1`) | `32.9 / 49.4` (`46.5`, `1.78`) | `36.9 / 58.5` (`53.4`, `2.44`) | `35.7 / 53.3` (**`53.8`**, `2.81`) | **`steps=3`** (`+49.1%`) | `1.38` |
| `2` | `36.4 / 49.7` (`56.8`) | `44.1 / 72.9` (`75.3`, `1.79`) | **`48.5 / 89.0`** (`86.4`, `2.62`) | `47.3 / 98.6` (`82.1`, `2.86`) | `steps=2/3` (`+44.5%~+52.2%`) | `1.35` |
| `4` | `51.3 / 87.1` (`91.6`) | **`54.5 / 101.4`** (`112.2`, `1.80`) | `52.8 / 115.5` (`94.3`, `2.22`) | `53.5 / 120.9` (`98.2`, `2.72`) | `steps=1` (`+22.5%`) | `1.47` |
| `8` | `63.2 / 135.2` (`131.4`) | `61.8 / 155.4` (`132.3`, `1.59`) | `59.9 / 162.4` (`134.6`, `2.02`) | **`62.2 / 117.9` (`169.8`, `3.02`)** | **`steps=3`** (`+29.3%`) | `1.58` |
| `12` | `64.2 / 137.5` (`135.8`) | `66.1 / 164.7` (`158.2`, `1.56`) | `71.8 / 171.8` (`221.9`, `2.34`) | **`73.6 / 213.3` (`223.9`, `2.58`)** | **`steps=3`** (`+64.9%`) | `1.34` |
| `16` | `69.3 / 157.2` (`164.0`) | `75.9 / 204.6` (`240.2`, `1.81`) | **`77.9 / 219.0` (`287.3`, `2.36`)** | `76.7 / 229.3` (`254.0`, `2.53`) | `steps=2/1` (`+75.1% / +46.4%`) | `1.23` |
| `24` | `77.1 / 211.6` (`210.7`) | **`85.0 / 303.8`** (`340.2`, `1.79`) | — | — | **`steps=1`** (`+61.4%`) | `1.11` |
| `32` | `81.8 / 229.2` (`263.4`) | **`88.1 / 352.3`** (`392.9`, `1.81`) | — | — | **`steps=1`** (`+49.2%`) | `1.21` |
| `48` | **`93.6`** `/ 395.3` (`422.2`) | `93.2 / 436.8` (`518.7`, `1.83`) | — | — | **`steps=0`**：**4K 端到端已转负（`93.2 < 93.6`，`65.9s vs 65.7s`）** | `1.49` |

### 3.3 交叉点与物理解析

1. **`steps=3` (`draft=4`) 拐点在 `bs=16`**：Verify token 数 `M = bs × 4`。在 `bs=16` 时 `M=64` 超过 `QSA_PACK_MAXM=32` 与 GEMV/HC 小 M 快路径区间，单步时延升至非 MTP 的 `2.20×`（`172.9 ms vs 78.7 ms`），短上下文 `n=512` 上净吞吐降至 **`-4.3%`（`194.4 vs 203.2`）**、端到端总吞吐 **`-8.8%`（`156.0 vs 171.0`）**；在 `bs=24` 时进一步扩大至 `-4.2%` 端到端负收益，且 `steps=2` 也落后于 `steps=1`（`216.6 vs 235.0`）。
2. **`steps=1` (`draft=2`) 的边界在 `bs=48`**：经过本轮 QSA 多行 split-K + Draft-Extend MUSA Graph + GDN warps=8 优化后，**`steps=1` 已彻底扭转早期在 `bs=16` 就崩盘的问题**，在 `bs=16..32` 稳定正收益；但到 **`bs >= 48`**：
   - `n=4096` 端到端吞吐 `mtp1=93.2` 已低于 `nonmtp=93.6`；
   - Break-even `accept_len` 升至 `1.45–1.63`（通用非源码场景一旦低于该值即亏）；
   - `intermediate_ssm`（按 `draft=4` 预留）在 `--max-running-requests 64` 时已占每卡显存约 `17.4 GiB`，若继续放开并发到 `96+` 会显著挤压 KV Cache，必须关闭 MTP 为高并发纯解码让路。

---

## 4. 已固化的 BS 自适应策略与端到端验收

基于上述物理规律与资源预算，固定三档确定性策略写入 [`tools/qfn_tp2_adaptive_mtp.json`](../tools/qfn_tp2_adaptive_mtp.json)：

```json
{
  "1":  {"candidate_steps": [3]},
  "16": {"candidate_steps": [1]},
  "48": {"candidate_steps": [0]}
}
```

- **档位语义**：
  - `1 <= bs < 16`：`steps=3, draft=4`（单流及小并发最高 3-step 投机加速）；
  - `16 <= bs < 48`：`steps=1, draft=2`（规避 `steps=3` 在 `bs=16+` 的负收益并保持 `M<=64` 高效率）；
  - `bs >= 48`：`steps=0, draft=1`（通过 `--speculative-adaptive` + `SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND=1` 动态关闭草稿，消除无谓计算/图开销）。
- **启动方式**：[`tools/run52_qfn_w4_tp2_mtp_adaptive.sh`](../tools/run52_qfn_w4_tp2_mtp_adaptive.sh) 使用 `--max-running-requests 64 --cuda-graph-bs-decode 1 2 4 8 12 16 24 32 48 64 --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --speculative-adaptive --speculative-adaptive-config /h/qfn_tp2_adaptive_mtp.json`。
- **端到端验证结果**（同一服务实例连续执行，日志 `sgl52_qfn_w4_tp2_mtp_adaptive.log`）：
  - 启动建图耗时 `113s`，三档运行态均成功构建（`steps=0` 仅占 `0.84 GB`，`steps=1` 仅占 `1.35 GB`），`max_mamba_cache_size=64` 保留 `640,320` KV tokens。
  - 运行期实际触发全向切换：`3 -> 1`（12次）、`1 -> 3`（13次）、`3 -> 0`（2次）、`0 -> 1`（4次）、`1 -> 0`（3次）、`0 -> 3`（1次），所有并发 `musa_graph=True` 比例 **100%**，`QSA_PACK_FALLBACK_COUNT=0`，`LOG_ERROR_COUNT=0`。
  - `n=512 (bs=1..64)` `bench_bs` pure-decode：`66.2 / 97.4 / 157.1 / 187.1 / 170.7 / 194.9 / 276.8 / 320.4 / 406.7 / 421.8 tok/s`（日志 `eff_tps`: `48.9 / 92.9 / 89.9 / 185.0 / 167.1 / 228.0 / 297.1 / 352.5 / 402.8 / 474.4 tok/s`）。
  - `n=4096 (bs=1..48)` `bench_bs` pure-decode：`51.7 / 90.5 / 240.7 / 157.3 / 174.3 / 214.2 / 293.1 / 343.0 / 347.0 tok/s`（日志 `eff_tps`: `53.7 / 82.8 / 90.9 / 165.1 / 208.0 / 233.7 / 352.0 / 399.5 / 394.6 tok/s`）。
  - 从 `bs=48/64`（`steps=0`）回切至 `bs=1`（`steps=3`）后二次运行 `ruler`，仍然 **`C1=C2=C3_50=C3_59=0.0`（PASS）**。

---

## 5. `bs=1..256` 全范围扩展与 非 MTP vs 自适应 MTP 全量对比

为支持在 `--max-running-requests 256` 下单实例自适应覆盖从 `bs=1` 到 `bs=256`（与 `README.md` 案例一对齐），补充以下四项工程改造：

1. **`steps=0`（`draft_token_num=1`）原地 GDN 解码（`gdn_backend.py`、`spec_utils.py`）**：
   当 `is_target_verify` 且 `draft_token_num == 1` 时直接调用 `causal_conv1d_update` + `packed_decode`（或 `decode`）原地更新 `conv_states` 与 `ssm_states`，完全绕过 `intermediate_ssm` / `intermediate_conv_window` 读写，并跳过 verify 后 `update_mamba_state_after_mtp_verify` 散射开销。
2. **自适应 `mamba_spec_state_size` 裁剪（`kv_cache_configurator.py`）**：
   检测到所有高于 `max(nonzero_bs)=32` 的档位均为 `[0]`（原地解码）后，自动将 `mamba_spec_state_size` 从 `256` 裁剪为 `32`，使每卡 `intermediate_ssm` 由估算 `~54.8 GB` 降至 **`6.96 GB`**，为 `max_mamba_cache_size=256` 保留 `477,504` KV tokens。
3. **自适应分档 MUSA Graph 剪枝生效与 `steps=0` 免建图（`scheduler.py`、`eagle_worker_v2.py`）**：
   - 修复 `_override_worker_state` 未同步更新 `cuda_graph_config.decode.bs` 的问题（`base_cuda_graph_runner.py` 实际读取该字段），使三档精确按归属捕获：`steps=3` 仅捕 `[1, 2, 4, 8, 12]`、`steps=1` 仅捕 `[16, 24, 32]`、`steps=0` 仅捕 `[48, 64, 128, 192, 256]`，且 `steps=0` + `SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND=1` 跳过 `draft_extend` 捕图。
   - 在 `scheduler.py:init_all_cuda_graphs()` 缩窄初始 `cfg_bs.bs` 前，按所有自适应档位最大值（`max(12×4, 32×2, 256×1) = 256` 行）预建 `GraphSharedOutput._process_shared`，避免后续 `steps=0` 在 `bs=256` 触发 `shared logits buffer holds 48 rows but caller needs 256`。

### 5.1 实测结果（同一服务配置、`--max-running-requests 256`、`0` 错误、`graph=100%`）

**Prefill（`bench.py`，`/h/ids_20k.json`，`new=1`，warmup + 5 轮 trimmed mean）与 `4096+128`：**

| 指标 | 非 MTP（[`run52_qfn_w4_tp2_nomtp.sh`](../tools/run52_qfn_w4_tp2_nomtp.sh)） | 自适应 MTP（[`run52_qfn_w4_tp2_mtp_adaptive.sh`](../tools/run52_qfn_w4_tp2_mtp_adaptive.sh)） |
|---|---:|---:|
| `1K` Prefill (`tok/s`) | **2,351.7** | 2,124.5 |
| `4K` Prefill (`tok/s`) | **3,573.1** | 3,413.3 |
| `16K` Prefill (`tok/s`) | **3,997.8** | 3,831.6 |
| `4096+128` Decode / Prefill (`tok/s`) | `35.81 / 3,611.2` | **`52.80` (`+47.4%`) / `3,424.4`** |
| `cmp_truth` vs W3 (`mean/max diff`) | `0.00000 / 0.00000` | **`0.00000 / 0.00000`** |
| `ruler`（含 `bs=256` 回切 `bs=1` 复验） | PASS (`0.0`) | **PASS (`0.0` × 2)** |

**并发 Pure Decode（`bench_bs.py --n 512 --new 128 --base 64`，`total / pure-decode` + 日志 `median tok/s`）：**

| bs | 非 MTP `total / pure` (`log_med`) | 自适应 MTP `total / pure` (`log_med`) | 纯解码提升 | 运行档位 |
|---:|---:|---:|---:|---|
| `1` | `35.4 / 38.5` (`36.3`) | **`46.3 / 63.1`** (`51.2`) | **`+63.9%`** | `steps=3` |
| `8` | `131.2 / 144.9` (`151.4`) | **`143.4 / 191.6`** (`178.9`) | **`+32.2%`** | `steps=3` |
| `16` | `172.8 / 198.3` (`200.7`) | **`194.2 / 220.1`** (`240.8`) | **`+11.0%`** | `steps=1` |
| `32` | `266.3 / 306.7` (`358.1`) | **`274.9 / 346.0`** (`375.4`) | **`+12.8%`** | `steps=1` |
| `64` | `331.6 / 381.4` (`466.3`) | **`342.8 / 419.8`** (`515.4`) | **`+10.1%`** | `steps=0` |
| `128` | `473.4 / 682.0` (`750.5`) | **`487.8 / 710.0`** (`855.9`) | **`+4.1%`** | `steps=0` |
| `192` | `510.1 / 729.6` (`866.9`) | **`530.9 / 797.6`** (`989.9`) | **`+9.3%`** | `steps=0` |
| `256` | `562.0 / 909.0` (`996.5`) | **`575.9 / 988.0`** (**`1,096.3`**) | **`+8.7%`** | `steps=0` |
