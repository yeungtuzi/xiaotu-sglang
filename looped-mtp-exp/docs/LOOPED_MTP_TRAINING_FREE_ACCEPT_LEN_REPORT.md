# Qwen-Flash-Next Looped MTP 实验汇总报告：免训练接受长度优化与 MTT S5000 循环原型硬件验证

- **Git 分支 / Worktree**：`feat/looped-mtp`（[/root/lvllm/repos/xiaotu-sglang-looped-mtp](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp)）
- **硬件与后端**：`2 × MTT S5000`（`MP31`，GPU 0–1，MUSA 5.2.0 + MCCL 2.4.0，容器 `qfn-looped-mtp`，运行源码目录 `/home/<remote-user>/s5000/sgl-musa-0516/python/sglang`）
- **基座与草稿模型**：`/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4`；以及 Phase 2 预抽离的纯 `BF16` MTP 独立权重 `/h/looped_mtp/qfn_mtp_bf16`
- **基线报告参考**：[`dev-docs/LOOPED_MTP_PHASE1_BASELINE.md`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/dev-docs/LOOPED_MTP_PHASE1_BASELINE.md)

---

## 1. 核心摘要与关键发现

在等待蒸馏数据的前置阶段，我们按要求对现有 `Qwen-Flash-Next`（qfn）开展了两条主线工作：**免训练最大化单步草稿接受长度（$\gamma$）与瓶颈根因剖析**，以及 **权重绑定纯 Dense Looped MTP（`--mtp-loop-steps R`）原型实现与 MTT S5000 全 MUSA Graph 硬件实测**。关键结论如下：

1. **修复 3 个底层 Bug，单步接受长度 $\gamma$ 最高提升 `+43.6%`**：
   - 修复 QSA MTP 共享稀疏索引 `QSAMTPSharedSparseIndices.lookup()` 的 `-1` 空洞 Bug、扩大 `qsa_ring_stride` 至 `3 * compress_ratio` 以解除 `K >= 5` 限制，并移除远端 Triton `fused_moe_kernel` 中的残留调试打印块。
   - 在推荐免训练草稿步数 $K^* = 6$（`--speculative-num-steps 6 --speculative-num-draft-tokens 7`）下，相比 Phase 1 `K=3` 基线（`3.215`）：
     - `temp=0.0, BS=1`：$\gamma$ 从 `3.215` 跃升至 **`4.348`（`+35.2%`）**，数学推理子集达 **`4.830`**；`BS=4` 达 **`4.395`**。
     - `temp=0.6, BS=1`：$\gamma$ 从 `3.039` 升至 **`4.214`（`+38.7%`）**，数学推理达 **`5.086`**，Decode 吞吐提升 `+6.6%`（`54.04 -> 57.60 tok/s`，相对 `K=3` 修复版）。
     - 若推进到 $K=7$：`BS=4` $\gamma$ 进一步升至 **`4.665`**（`+43.6%` vs `K=3` 修复版），同时 `BS=4 agg_decode` 达 **`105.26 tok/s`**；但在多数 Batch 上边际收益趋平。
2. **揭示“$\gamma$ 大涨 `+35%` 但端到端 Decode `tok/s` 持平”的精确硬件原因（验证 Looped MTP 核心假设）**：
   - 当投机步数从 $K=3$ 增至 $K=6$，主干 Verify 单步送入 MoE 的 Token 数从 $M=4\times BS$ 升至 $M=7\times BS$。512 选 10 路由的激活专家数大幅膨胀（`BS=1` 下约 40 -> 70 个专家），加之跨越 MTT S5000 融合算子的 `MAXM=4/8` 阈值峭壁（`QFNMX_FP8_GEMV_MAXM=4`、`QFNMX_HC_READ_MAXM=4`、`QFNMX_MOE_MAXM=8`、`QFNMX_QSA_TOPK_MAXM=8`）：
     - `BS=1` 下 $T_{\text{verify}}$ 从 `38.10 ms` 涨到 **`48.81 ms`**（`+10.71 ms`），且 $T_{\text{draft}}$ 从 `5.80 ms` 涨到 `12.38 ms`；
     - `BS=2` 下 $M=14 > 8$ 跌出 `MOE_V4/QSA_TOPK/HC_COMBINE` 小 M 融合路径，导致 $T_{\text{verify}}$ 直接翻倍（`50.18 ms -> 100.86 ms`），`agg_decode` 从 `98.12` 跌至 `70.12 tok/s`。
   - **实验反过来强力验证了 Looped MTP 策略的正确性**：靠单纯加长 $K$ 换取 $\gamma$ 会付出昂贵的主干 MoE Verify 显存带宽代价；保持中等 $K$（例如 $K=3$ 或 `BS=1` 下的 $K=4\sim 6$），在驻留片上缓存的单个 NextN 模块内部通过纯 Dense 循环迭代推高单步接受率，才能把节省下来的 Verify 次数转化为净 Decode 吞吐加速。
3. **完成 `--mtp-loop-steps R` 原型及 3 种模式 MUSA Graph 实测（`dense_shared` / `ffn` / `full`）**：
   - **100% MUSA Graph 捕获与零误差**：在 `R=1, 2, 3` 及全部三种模式下，Target Verify、Draft Decode、Draft Extend 三张 MUSA Graph 全部 `100.0%` 命中，`ruler.py` 确定性/因果性/一致性全 `0.0`，无推理错误（`err=0`）。
   - **实测 $\Delta T_{\text{loop}}$ 显著优于 Phase 1 保守估计**：
     - **`dense_shared`（纯 BF16 共享专家 + HC，0 KV 读 / 0 MoE 路由）**：在 $K=3, BS=1$ 下每增加 1 轮循环，单次 Draft 前向仅增加 **`+0.105 ms`**（`R=2`）至 **`+0.131 ms`**（`R=3` 均值），整轮（`2` 次 decode + `1` 次 extend）仅多花 **`+0.375 ms`（`+0.77%` 总轮次耗时）**，盈亏平衡只需多接受 **`+0.025` tokens/轮**（跨 `BS=1..8` 理论上限 $R_{\max} \approx 24.5\sim 66.2$）。
     - **`ffn`（0 KV 读，复用完整 MoE MLP）**：`BS=1` 整轮额外耗时 `+0.800 ms`（`dense_shared` 的 **2.1×**）；`BS=8` 时因 extend 阶段大 M MoE 权重读取开销显著放大，`T_extend` 跳涨 `+2.64 ms`，整轮额外耗时达 `+3.745 ms`（`dense_shared` 的 **7.2×**）。
     - **`full`（复用 QSA 全注意力且首轮写 KV、后续轮 `save_kv_cache=False` 并复用缓存 `topk_indices`）**：即便是短序列测试，`BS=1` 整轮额外耗时达 `+1.705 ms`（`dense_shared` 的 **4.5×**），`BS=8` 达 `+5.000 ms`（`dense_shared` 的 **9.6×**）。
   - **Phase 2 BF16 蒸馏链路就绪**：已完成 1,565 个纯 BF16 MTP 张量的离线反量化抽取（[`/h/looped_mtp/qfn_mtp_bf16`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/extract_bf16_mtp.py)），并在 `--speculative-draft-model-path /h/looped_mtp/qfn_mtp_bf16` + `R=2 dense_shared` 下完成端到端 TP=2 MUSA Graph 实测验证（显存 `+1.73 GB/rank`，`graph=100%`，`ruler=0.0`）。

---

## 2. 修复的三个关键 Bug

### 2.1 `QSAMTPSharedSparseIndices.lookup()` `-1` 空洞 Bug
- **源码**：[`src/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py#L178-L246)
- **根因**：`capture()` 将长度补 `0`/`-1` 对齐到 `token_topk=2048`，而 `lookup()` 把新 Draft 的尾Token 逻辑位置硬塞在矩阵最右侧固定列 `out[:, -tail_width:]`（`2051..2051+K`）。当真实前缀长度 `< 2048`（或即使更长但有稀疏 `-1` 空洞）时，中间留出大量 `-1` 空洞；下游 `_compact_kv` 按“前缀有效索引连续左紧凑、遇到 `-1` 截断”假设执行，导致 `draft_decode` 步骤丢弃全部新 Draft 的尾 Token KV，读到 `self._fa2_scratch` 脏数据。
- **修复**：初始化 `self.indices` 全为 `-1`（列 0 为 `0`），在 `capture()` 中记录 `self.valid_count`，在 `lookup()` 中通过 `out.scatter_(1, dst_cols, tail_vals)` 将 Draft 尾索引紧贴在 `valid_count` 之后连续左紧凑写入。
- **单测验证**：[`tools/looped_mtp/test_qsa_mtp_fix.py`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/test_qsa_mtp_fix.py) 本地（NumPy）及容器（真实 PyTorch CPU）全过（`ALL_TESTS_PASSED`）；`K=3, BS=1, temp=0.0` 下 `agg_decode` 立刻由 `63.40` 提至 **`66.95 tok/s`（`+5.6%`）**，`err` 从 `1568` 清零为 **`0`**。

### 2.2 `qsa_ring_stride` 在 `K >= 5` 时的环状覆盖别名 Bug
- **源码**：[`src/python/sglang/srt/layers/attention/qsa/metadata.py`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/layers/attention/qsa/metadata.py) 与 `qwen_sparse_attn_backend.py`
- **根因**：原 `qsa_ring_stride(ratio) = 2 * ratio = 8` 仅容许 `draft_tokens <= 8`（实际最大 `draft_tokens + (ratio - 1) > 8` 在 `draft_tokens >= 6` 即 `K >= 5` 时产生环形下标覆盖）。
- **修复**：将 `qsa_ring_stride(ratio)` 提升至 `3 * ratio`（`12`），同步放宽 `_require_chain_speculation` 上限为 `qsa_ring_stride(ratio) - ratio + 1 = 10`（支持最大 $K=8$、`draft_tokens=9`）。远端幂等补丁：[`tools/looped_mtp/patch_qsa_mtp_fix.py`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/patch_qsa_mtp_fix.py)。

### 2.3 远端 Triton `fused_moe_kernel` 残留调试块
- **位置**：远端 `/h/sgl-musa-0516/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py`
- **根因**：`@triton.jit def fused_moe_kernel` 内部第 693–717 行残留 `# QFNMX_DBG_ARGS`（在核函数内调用主机 `globals()` / `print()`），在启用纯 BF16 `UnquantizedFusedMoEMethod` 走 Triton MoE 路径时直接触发 Triton 编译 `NameError('globals is not defined')`。
- **修复**：通过幂等补丁 [`tools/looped_mtp/patch_fix_remote_triton_moe_dbg.py`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/patch_fix_remote_triton_moe_dbg.py) 移除该调试块并保存 `.bak_pre_dbg_fix` 备份。

---

## 3. 免训练接受长度调优与瓶颈消融实验（$K=3\dots 7$）

### 3.1 `K=3` 修复前后对比与 `K=3..7` 全量对比（`256` tokens, `QFNMX_MTP_TIMER=0`, `graph=100%`）

| 实验配置 | 来源 JSON | Temp | BS | $\gamma$ (Mean Accept) | Accept Rate | Agg Decode (`tok/s`) | Agg E2E (`tok/s`) | Mean TPOT (`ms`) | `math` / `code` / `chat` $\gamma$ (BS=1) | 报错数 `err` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `K=3` Phase 1 修复前 | `p1_e2e_results.json` | 0.0 | 1 | 3.215 | 0.741 | 63.40 | 56.40 | 15.77 | 3.507 / 3.174 / 2.909 | 1568 |
| `K=3` QSA 修复后 | `res_k3_fixed.json` | 0.0 | 1 | 3.277 | 0.760 | **66.95** | **61.94** | **14.94** | 3.539 / 3.213 / 3.030 | **0** |
| `K=3` QSA 修复后 | `res_k3_fixed.json` | 0.0 | 2 | 3.272 | 0.757 | **98.12** | **89.13** | **19.13** | — | 0 |
| `K=3` QSA 修复后 | `res_k3_fixed.json` | 0.0 | 4 | 3.235 | 0.745 | 99.60 | 94.80 | 36.53 | — | 0 |
| `K=3` QSA 修复后 | `res_k3_fixed.json` | 0.0 | 8 | 3.256 | 0.752 | **157.41** | **150.70** | 45.17 | — | 0 |
| `K=4` QSA 修复后 | `res_k4_fixed_t0.json` | 0.0 | 1 | 3.697 | 0.677 | 62.36 | 57.82 | 16.04 | 4.085 / 3.728 / 3.200 | 0 |
| `K=4` QSA 修复后 | `res_k4_fixed_t0.json` | 0.0 | 2 | 3.793 | 0.702 | 70.32 | 65.69 | 26.53 | — | 0 |
| `K=4` QSA 修复后 | `res_k4_fixed_t0.json` | 0.0 | 4 | 3.724 | 0.686 | 98.69 | 94.08 | 34.79 | — | 0 |
| `K=4` QSA 修复后 | `res_k4_fixed_t0.json` | 0.0 | 8 | 3.565 | 0.646 | 149.65 | 143.62 | 43.99 | — | 0 |
| `K=5` QSA 修复后 | `res_k5_fixed_t0.json` | 0.0 | 1 | 3.793 | 0.560 | 59.89 | 55.59 | 16.70 | 4.518 / 3.523 / 3.368 | 0 |
| `K=5` QSA 修复后 | `res_k5_fixed_t0.json` | 0.0 | 2 | 4.154 | 0.633 | 70.91 | 66.26 | 25.69 | — | 0 |
| `K=5` QSA 修复后 | `res_k5_fixed_t0.json` | 0.0 | 4 | 3.886 | 0.582 | 95.75 | 91.36 | 35.49 | — | 0 |
| `K=5` QSA 修复后 | `res_k5_fixed_t0.json` | 0.0 | 8 | 4.055 | 0.615 | 156.35 | 150.02 | 40.92 | — | 0 |
| **`K=6` ($K^*$) 修复后** | `res_k6_fixed_t0.json` | 0.0 | 1 | **4.348** | 0.564 | 65.55 | 60.56 | 15.26 | **4.830** / 4.315 / **3.821** | 0 |
| **`K=6` ($K^*$) 修复后** | `res_k6_fixed_t0.json` | 0.0 | 2 | 4.367 | 0.564 | 70.12 | 65.64 | 25.35 | — | 0 |
| **`K=6` ($K^*$) 修复后** | `res_k6_fixed_t0.json` | 0.0 | 4 | 4.395 | 0.569 | 100.44 | 95.66 | 32.79 | — | 0 |
| **`K=6` ($K^*$) 修复后** | `res_k6_fixed_t0.json` | 0.0 | 8 | 4.307 | 0.554 | 149.95 | 144.03 | 41.70 | — | 0 |
| `K=7` QSA 修复后 | `res_k7_fixed_t0.json` | 0.0 | 1 | 4.472 | 0.499 | 61.84 | 57.37 | 16.17 | **5.297** / **4.364** / 3.737 | 0 |
| `K=7` QSA 修复后 | `res_k7_fixed_t0.json` | 0.0 | 2 | 4.561 | 0.513 | 68.80 | 64.42 | 25.79 | — | 0 |
| `K=7` QSA 修复后 | `res_k7_fixed_t0.json` | 0.0 | 4 | **4.665** | 0.528 | **105.26** | **99.83** | **30.81** | — | 0 |
| `K=7` QSA 修复后 | `res_k7_fixed_t0.json` | 0.0 | 8 | **4.623** | 0.522 | 146.75 | 140.99 | **40.60** | — | 0 |

#### `temp=0.6` 采样对比（`BS=1, 2`）

| 实验配置 | 来源 JSON | BS | $\gamma$ | Accept Rate | Agg Decode (`tok/s`) | `math` / `code` / `chat` $\gamma$ (BS=1) | 报错数 `err` |
|---|---|---:|---:|---:|---:|---|---:|
| `K=3` QSA 修复后 | `res_k3_fixed.json` | 1 / 2 | 3.003 / 3.122 | 0.667 / 0.708 | 54.04 / 85.20 | 3.325 / 3.147 / 2.473 | 0 |
| `K=4` QSA 修复后 | `res_k4_fixed_t06.json` | 1 / 2 | 3.436 / 3.277 | 0.612 / 0.574 | 53.34 / 57.73 | 3.959 / 3.606 / 2.709 | 0 |
| `K=5` QSA 修复后 | `res_k5_fixed_t06.json` | 1 / 2 | 3.886 / 4.080 | 0.582 / 0.619 | 55.55 / 65.78 | 4.491 / 4.042 / 3.084 | 0 |
| **`K=6` ($K^*$) 修复后** | `res_k6_fixed_t06.json` | 1 / 2 | **4.214** / 4.072 | 0.536 / 0.514 | **57.60** / 61.84 | **5.086** / 4.151 / **3.413** | 0 |
| `K=7` QSA 修复后 | `res_k7_fixed_t06.json` | 1 / 2 | 4.146 / **4.385** | 0.449 / 0.489 | 53.05 / 63.88 | **5.409** / **4.544** / 2.798 | 0 |
| `K=6` 严格无损拒绝采样 (`USE_REJ_SAMPLING=1`) | `res_k6_rejsamp_t06.json` | 1 / 2 / 4 / 8 | 3.864 / 3.850 / 4.032 / 3.931 | 0.481 / 0.475 / 0.507 / 0.493 | 52.11 / 58.76 / 88.78 / 132.49 | 4.465 / 3.979 / 3.103 | 0 |

### 3.2 `K=6` 分阶段耗时剖析、`MAXM=8` 失败实验与 BF16 MTP 对比

| 配置 | 来源 JSON | BS | $T_{\text{draft}}$ (全部步 / 单步) | $T_{\text{verify}}$ (`ms`) | $T_{\text{extend}}$ (`ms`) | $T_{\text{tot}}$ (`ms`) | 单步 $T_{\text{draft,1}}/T_{\text{verify}}$ | `R_max` (full / 0.5x) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `K=3` MXFP4 MTP (P1) | `p1_prof_results.json` | 1 / 2 / 4 / 8 | 5.80(2.90) / 6.14(3.07) / 6.47(3.24) / 6.98(3.49) | 38.10 / 50.18 / 105.61 / 132.32 | 5.16 / 5.67 / 7.78 / 8.74 | 49.14 / 61.93 / 119.81 / 148.45 | 0.076 / 0.061 / 0.031 / 0.026 | 2.38 / 3.76 (BS=1) |
| `K=6` MXFP4 MTP | `res_k6_prof.json` | 1 / 2 / 4 / 8 | 12.38(2.48) / 13.76(2.75) / 14.46(2.89) / 15.94(3.19) | **48.81** / **100.86** / 125.73 / 165.43 | 5.54 / 7.54 / 8.60 / 9.85 | 66.88 / 122.12 / 149.66 / 191.26 | 0.051 / 0.027 / 0.023 / 0.019 | 3.75 / 6.49 (BS=1) |
| `K=6` BF16 MTP | `res_k6_bf16mtp_prof.json` | 1 / 2 / 4 / 8 | 13.96(2.79) / 15.68(3.14) / 18.25(3.65) / 21.92(4.38) | 48.95 / 100.19 / 127.75 / 166.43 | 6.37 / 8.06 / 9.48 / 11.43 | 69.31 / 124.56 / 155.99 / 199.34 | 0.057 / 0.031 / 0.029 / 0.026 | — |

- **`MAXM=8` 放宽实验已证伪弃用**（`res_k6_maxm8_t0.json`）：尝试将 `QFNMX_FP8_GEMV_MAXM=8`, `QFNMX_HC_READ_MAXM=8`, `QFNMX_QSA_TOPK_MAXM=32` 后，虽然 `BS=2` `dec` 小升至 `72.99`、`BS=4` `104.62 tok/s`，但 **`BS=1` 反而更慢**（`64.63` vs `65.55 tok/s`，因 `mp31_fp8_gemv.mu` 仅对 `M=3,4` 走 `smem_kernel`，`M=5..7` 落入通用 `dyn_kernel`），且 **`BS=8` 直接发生 2 次错误并触发 MUSA Runtime 崩溃**（`err=2`，`e2e` 跌至 `103.44 tok/s`）。最终结论：**永久保留经验证的默认阈值 `MAXM=4, QSA_TOPK_MAXM=8`**。
- **FP8 MTP TP=2 直接加载可行性结论**：`--speculative-draft-model-quantization fp8` 在 TP=2 下触发 `ValueError: output_size = 320 is not divisible by block_n = 128`（源权重 scale 维度 `[20, 5]` 无法均分给 2 卡）。通过 [`extract_bf16_mtp.py`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/extract_bf16_mtp.py) 离线反量化生成纯 BF16 独立 MTP checkpoint（`1,565` 个张量，`4.856 GiB`）可 cleanly 加载（仅 `+1.73 GB/rank` 显存，`BS=1` $\gamma=4.267$、`dec=60.98 tok/s`，`BS=8` $\gamma=4.289$、`dec=144.27 tok/s`，单步草稿多 `+0.31 ms/step`）。

---

## 4. Looped MTP（`--mtp-loop-steps R`）原型架构与 MTT S5000 硬件实测

### 4.1 工程实现与关键设计细节

1. **CLI 与环境变量统一控制**：
   - 在远端 [`server_args.py`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/patch_looped_mtp.py) 新增 5 个参数（并在 `qwen4_exp.py` `_resolve_mtp_loop_config()` 中实现 CLI 优先、Env 次之）：
     - `--mtp-loop-steps R` / `QFNMX_MTP_LOOP_STEPS`（默认 `1`）
     - `--mtp-loop-mode {dense_shared,ffn,full}` / `QFNMX_MTP_LOOP_MODE`（默认 `dense_shared`）
     - `--mtp-loop-gate` / `QFNMX_MTP_LOOP_GATE`（默认 `1.0`，用于初始化 `mtp.mtp_loop_gates`）
     - `--mtp-loop-anchor` / `QFNMX_MTP_LOOP_ANCHOR`（默认 `0.0`，向第 0 轮输出做锚定混合）
     - `--disable-mtp-loop-extend` / `QFNMX_MTP_LOOP_EXTEND=0`（默认 `True`，允许只在 `draft_decode` 循环）
2. **`R=1` 逐比特不变量**：当 `not _do_mtp_loop`（包含所有 `R=1` 运行及全部 Target 主干网络）时，走完全未经改动的原始 `layer(...)` 与 `hc_norms` 路径。
3. **`ResidualStream` 与无 Boundary 冲突设计**（[`qwen4_exp.py`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/models/qwen4_exp.py)）：
   - **`dense_shared`（`_run_dense_shared_ffn_stage`）**：直接复用 `self.mlp_hyper_connection.mix/combine` 与 `self.mlp._forward_shared_experts(x_mixed, apply_gate=True)`；当 TP 分片且非复制式共享专家时执行单次 `tensor_model_parallel_all_reduce`。全程 **0 KV 读取、0 MoE 路由、0 `lm_head` 调用**。
   - **`ffn`（`_run_ffn_refine_stage`）**：绕过依赖 `_AttnUpdate` 状态的 `ffn_boundary.prepare`（避免触发 `gated.py:_FfnReadout.read` `NotImplementedError`），直接复用 `mlp_hyper_connection.mix` + `qwen4_decode_moe` / `self.mlp(..., defer_finalize=False)` + `mlp_hyper_connection.combine`。全程 **0 KV 读取**。
   - **`full`**：首轮 `r=0` 正常写 KV 并通过 `return_topk=True` 捕获 `topk_indices`；后续 `r=1..R-1` 重置 `residual_batch.start(forward_batch)` 并向 `layer` 传入 `save_kv_cache=False, cached_topk_indices=_cached_topk, return_topk=False`，保证即使循环多轮，QSA KV cache 写入和 Indexer/共享稀疏索引表更新均严格只执行 1 次。
   - **可学习残差门控与状态对齐**：注册 `BF16` 参数 `mtp_loop_gates`（长度 `R-1`），循环更新为 `h = h_prev + gate * (h_cand - h_prev)`（再可选 `anchor` 混合），循环结束后调用 `residual_batch.set_written(hidden_states, forward_batch)` 并置 `normalized_input = None`，使最终 `hyper_connection_mixer` 对精炼后的隐状态重新归一化。
4. **Checkpoint 兼容性**（[`qwen4_exp_mtp.py`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/src/python/sglang/srt/models/qwen4_exp_mtp.py)）：未微调原权重缺少 `mtp.mtp_loop_gates` 时自动使用初始 `mtp_loop_gate` 并标记已加载；Phase 2 微调后保存包含 `mtp.mtp_loop_gates` 的 checkpoint 可直接无缝加载。
5. **单元测试全通过**：[`tools/looped_mtp/test_looped_mtp_unit.py`](file:///root/lvllm/repos/xiaotu-sglang-looped-mtp/tools/looped_mtp/test_looped_mtp_unit.py) 在本地及容器内（真实 PyTorch BF16 CPU + 真实 `ResidualStream` 并直接针对已打补丁的远端 `qwen4_exp.py` / `qwen4_exp_mtp.py`）均返回 `ALL_TESTS_PASSED`。

### 4.2 MTT S5000 TP=2 硬件实测对比（`K=3`, `draft_tokens=4`, `temp=0.0`, `QFNMX_MTP_TIMER=1`）

> 注：L0–L5 全部在同一台服务器上开启 `QFNMX_MTP_TIMER=1` 实测（因而其 `agg_decode` 均包含约 `~5%` 的分阶段 `musa.synchronize()` 计时同步开销，同口径互相可比；纯无同步开销时 `L0 (R=1, BS=1)` 为 `66.95 tok/s`）。所有 6 组实验的 **`ruler.py`（C1/C2/C3）均为 `0.0`**、**MUSA Graph 命中率均为 `100.0%`**、**`err = 0`**。

| 实验编号与配置 | 来源 JSON | BS | $\gamma$ | `graph_pct` / `err` | $T_{\text{draft}}$ (2步 / 单步) | $T_{\text{verify}}$ (`ms`) | $T_{\text{extend}}$ (`ms`) | $T_{\text{tot}}$ (`ms`) | 相对 R=1 $\Delta T_{\text{draft,1}}$ / $\Delta T_{\text{ext}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **L0**: `R=1` 回归验证 | `res_loop_k3_r1*.json` | 1 | **3.277** | 100.0% / 0 | 5.68 / **2.84 ms** | 38.14 | **5.17** | **48.98** | `0` / `0` (`p1` 与 `res_k3_fixed` 一致) |
| **P1**: `R=1` 原生全 BS 参考 | `p1_prof_results.json` | 2 / 4 / 8 | 3.272 / 3.235 / 3.256 | 100.0% / 0 | 3.07 / 3.24 / 3.49 (单步) | 50.18 / 105.61 / 132.32 | 5.67 / 7.78 / 8.74 | 61.93 / 119.81 / 148.45 | 基线 |
| **L1**: `R=2, dense_shared, gate=0.05` | `res_loop_k3_r2_dense*.json` | 1 | 3.246 | 100.0% / 0 | 5.89 / **2.94 ms** | 38.14 | 5.33 | 49.42 | **`+0.105 ms`** / **`+0.165 ms`** |
| **L1**: `R=2, dense_shared, gate=0.05` | `res_loop_k3_r2_dense*.json` | 2 | 3.220 | 100.0% / 0 | 6.31 / 3.15 ms | 50.20 | 5.80 | 62.28 | `+0.085 ms` / `+0.130 ms` |
| **L1**: `R=2, dense_shared, gate=0.05` | `res_loop_k3_r2_dense*.json` | 4 | **3.287** | 100.0% / 0 | 6.77 / 3.38 ms | 106.77 | 8.15 | 121.80 | `+0.150 ms` / `+0.375 ms` |
| **L1**: `R=2, dense_shared, gate=0.05` | `res_loop_k3_r2_dense*.json` | 8 | 3.203 | 100.0% / 0 | 7.32 / 3.66 ms | 134.56 | 8.92 | 150.53 | `+0.170 ms` / `+0.180 ms` |
| **L2**: `R=3, dense_shared, gate=0.05` | `res_loop_k3_r3_dense*.json` | 1 | 3.256 | 100.0% / 0 | 6.21 / 3.10 ms | 37.86 | 5.57 | 49.65 | 每轮 `+0.131 ms` / `+0.198 ms`（线性扩展） |
| **L2**: `R=3, dense_shared, gate=0.05` | `res_loop_k3_r3_dense*.json` | 2 / 4 / 8 | 3.293 / 3.251 / 3.225 | 100.0% / 0 | 3.28 / 3.48 / 3.83 (单步) | 50.35 / 108.33 / 134.34 | 5.93 / 8.39 / 9.30 | 62.88 / 123.67 / 151.45 | 每轮 `+0.11~0.17` / `+0.13~0.31 ms` |
| **L3**: `R=2, ffn, gate=0.05` | `res_loop_k3_r2_ffn*.json` | 1 | **3.303** | 100.0% / 0 | 6.10 / **3.05 ms** | 38.25 | 5.55 | 49.93 | `+0.210 ms` / `+0.380 ms` (`2.1×` vs dense) |
| **L3**: `R=2, ffn, gate=0.05` | `res_loop_k3_r2_ffn*.json` | 2 / 4 / 8 | 3.220 / 3.210 / 3.238 | 100.0% / 0 | 3.33 / 3.60 / 4.04 (单步) | 50.40 / 107.84 / 133.77 | 6.21 / 9.98 / **11.38** | 63.27 / 125.22 / 153.25 | `BS=8` `+0.555 ms` / **`+2.635 ms`** (`7.2×`) |
| **L4**: `R=2, full, gate=0.05` | `res_loop_k3_r2_full*.json` | 1 | 3.251 | 100.0% / 0 | 6.58 / **3.29 ms** | 38.24 | **5.98** | 50.84 | `+0.448 ms` / `+0.810 ms` (`4.5×` vs dense) |
| **L4**: `R=2, full, gate=0.05` | `res_loop_k3_r2_full*.json` | 2 / 4 / 8 | 3.246 / 3.266 / 3.240 | 100.0% / 0 | 3.73 / 4.04 / 4.54 (单步) | 50.63 / 107.80 / 136.12 | 6.70 / 10.41 / **11.65** | 64.72 / 126.49 / 157.20 | `BS=8` `+1.045 ms` / **`+2.910 ms`** (`9.6×`) |
| **L5**: `R=2, dense_shared` (**BF16 独立 MTP**) | `res_loop_k3_r2_dense_bf16mtp*.json` | 1 / 8 | 3.251 / 3.143 | 100.0% / 0 | 6.33(**3.17**) / 9.50(**4.75**) | 38.15 / 134.46 | 5.83 / 10.20 | 50.34 / 154.12 | 全链路 BF16 MTP + Looped MTP 100% 捕获跑通 |

> **零样本（Zero-shot）观察**：在完全未经过 Looped 目标微调的权重上以 `gate=0.05` 做小幅残差精炼，平均 $\gamma$ 基本维持原水平（属于预期内行为，零样本局部波动在 `3.21 ~ 3.30`，如 `L3 BS=1` `code` 从 `3.213 -> 3.282`、`L2 BS=2` `3.272 -> 3.293`）。进一步把 `R=2,3,4` 转化为稳定的 $\gamma$ 净增益，需进入 Phase 2 轻量蒸馏微调。

### 4.3 基于硬件实测 $\Delta T_{\text{loop}}$ 更新的盈亏平衡 $\Delta\gamma$ 与 $R_{\max}$ 表（$K=3$, 每轮 $n_{\text{calls}} = 3$）

使用实际测得的每轮开销 $\Delta T_{\text{round}} = 2 \cdot \Delta T_{\text{draft,1}} + \Delta T_{\text{extend}}$，真实硬件下加速盈亏平衡所需的每轮最低接受长度增量 $\Delta\gamma_{\text{req}}$ 及理论上限 $R_{\max}$ 如下：

| BS | 模式 (`R=2` 实测，及 `R=3` 均值) | 单轮额外耗时 $\Delta T_{\text{round}}$ (`ms`) | 占整轮 $T_{\text{tot}}(1)$ 比例 | $R=2$ 盈亏平衡 $\gamma_{\text{req}}$ ($\Delta\gamma_{\text{req}}$) | 理论最大轮数 $R_{\max}$ |
|---:|---|---:|---:|---:|---:|
| **1** | `dense_shared` (`R=2`) | **+0.375 ms** | **+0.77%** | **3.3019 (`+0.0251`)** | **29.83** |
| **1** | `dense_shared` (`R=3` 均摊每轮) | +0.460 ms | +0.94% | 3.3076 (`+0.0308`) | **24.50** |
| **1** | `ffn` (`R=2`) | +0.800 ms | +1.63% | 3.3303 (`+0.0535`) | 14.51 |
| **1** | `full` (`R=2`) | +1.705 ms | +3.48% | 3.3909 (`+0.1141`) | 7.34 |
| **2** | `dense_shared` (`R=2`) | **+0.300 ms** | **+0.48%** | **3.2874 (`+0.0158`)** | **46.96** |
| **2** | `ffn` (`R=2`) | +1.065 ms | +1.72% | 3.3279 (`+0.0563`) | 13.95 |
| **2** | `full` (`R=2`) | +2.350 ms | +3.79% | 3.3957 (`+0.1241`) | 6.87 |
| **4** | `dense_shared` (`R=2`) | **+0.675 ms** | **+0.56%** | **3.2536 (`+0.0182`)** | **42.95** |
| **4** | `ffn` (`R=2`) | +2.925 ms | +2.44% | 3.3144 (`+0.0790`) | 10.68 |
| **4** | `full` (`R=2`) | +4.255 ms | +3.55% | 3.3503 (`+0.1149`) | 7.65 |
| **8** | `dense_shared` (`R=2`) | **+0.520 ms** | **+0.35%** | **3.2674 (`+0.0114`)** | **66.23** |
| **8** | `ffn` (`R=2`) | +3.745 ms | +2.52% | 3.3381 (`+0.0821`) | 10.06 |
| **8** | `full` (`R=2`) | +5.000 ms | +3.37% | 3.3657 (`+0.1097`) | 7.78 |

**架构启示**：`dense_shared` 仅复用 ~10 MB BF16 `shared_expert` 与 `GatedResidual`，在 MTT S5000 上具备极高 L2 命中率与零 MoE/KV 带宽开销；相比 Phase 1 按 `0.5 * T_draft,1` 估算的 `+0.285 tokens` 门槛，`BS=1` 实际盈亏平衡门槛低至 **`+0.025` tokens/轮（`+0.77%`）**，`BS=8` 更低至 **`+0.011` tokens/轮（`+0.35%`）**。

### 4.4 零样本 `R=3, K=7` 门控与模式消融（验证“不微调单靠循环能否提 $\gamma$”）

为直接回答“不微调 MTP 权重，仅在 `K=7`（`draft_tokens=8`）下开启 `R=3` 循环是否能稳定提高接受长度”，我们在 `QFNMX_MTP_TIMER=0` 干净模式下对照 `K=7, R=1` 基线（`res_k7_fixed_t0.json` / `res_k7_fixed_t06.json`）实测了门控强度梯度与 `ffn` 模式：

| 实验编号与配置 | 来源 JSON | Temp | BS | $\gamma$ (`Δ vs R=1`) | Accept Rate | Agg Decode (`tok/s`) | `math` / `code` / `chat` $\gamma$ (BS=1) | `graph` / `err` |
|---|---|---:|---:|---|---:|---:|---|---:|
| **`K=7, R=1` 基线** | `res_k7_fixed_t0.json` | 0.0 | 1 / 2 / 4 | 4.472 / 4.561 / **4.665** | 0.499 / 0.513 / 0.528 | 61.84 / 68.80 / **105.26** | 5.297 / 4.364 / 3.737 | 100.0% / 0 |
| **`K=7, R=1` 基线** | `res_k7_fixed_t06.json` | 0.6 | 1 | **4.146** | 0.449 | **53.05** | 5.409 / 4.544 / 2.798 | 100.0% / 0 |
| **K7-1**: `R=3, dense_shared, gate=0.05` | `res_loop_k7_r3_dense_g005_t0.json` | 0.0 | 1 | 4.511 (`+0.039`) | 0.505 | 61.68 | 5.333 / 4.389 / 3.793 | 100.0% / 0 |
| **K7-1**: `R=3, dense_shared, gate=0.05` | `res_loop_k7_r3_dense_g005_t0.json` | 0.0 | 2 / 4 | 4.551 (`-0.010`) / 4.665 (`0.000`) | 0.512 / 0.525 | 68.33 / 104.02 | — | 100.0% / 0 |
| **K7-2**: `R=3, dense_shared, gate=0.20` | `res_loop_k7_r3_dense_g020_t0.json` | 0.0 | 1 / 4 | **4.613 (`+0.141`)** / 4.330 (`-0.335`) | 0.516 / 0.480 | **62.65** / 94.50 | 5.333 / 4.364 / **4.129** | 100.0% / 0 |
| **K7-2**: `R=3, dense_shared, gate=0.20` | `res_loop_k7_r3_dense_g020_t06.json` | 0.6 | 1 | 3.916 (`-0.230`) | 0.417 | 49.07 | 4.923 / 3.821 / 3.084 | 100.0% / 0 |
| **K7-3**: `R=3, dense_shared, gate=1.00` | `res_loop_k7_r3_dense_g100_t0.json` | 0.0 | 1 | **2.713 (`-1.759`)** | 0.243 | 36.89 | 2.714 / 2.685 / 2.753 | 100.0% / 0 |
| **K7-4**: `R=3, ffn, gate=0.05` | `res_loop_k7_r3_ffn_g005_t0.json` | 0.0 | 1 / 4 | **4.602 (`+0.130`)** / 4.551 (`-0.114`) | 0.519 / 0.509 | 60.62 / 97.91 | 5.371 / 4.364 / **4.064** | 100.0% / 0 |

**关键结论与稳定性注记**：
1. **单靠免微调循环无法“稳态、泛化”地推高 $\gamma$**：
   - 在 **贪心 (`t=0.0`) + `BS=1`** 上，轻量门控（`dense_shared gate=0.05 -> 4.511`、`gate=0.20 -> 4.613`、`ffn gate=0.05 -> 4.602`）确实在对话类等局部点位带来 `+0.04 ~ +0.14` 的偶然/弱增强（`gate=0.20 BS=1` 吞吐也小升至 `62.65 tok/s`）。
   - 但同一组权重一换到 **`BS=4`**（`4.330` / `4.551` vs `4.665`）或 **`temp=0.6` 采样分布**（`3.916` vs `4.146`）立刻出现回撤；而全权重直连 **`gate=1.00`** 时，$\gamma$ 更是急剧跌至 **`2.713`（接受率腰斩至 `0.243`）**。
   - 原因非常明确：原版单层 MTP 的权重与 `lm_head` 只针对 **1 次前向（$R=1$）后的隐状态流形** 做过对齐；未经过 Looped 蒸馏训练的同层多轮叠加会把隐藏表征推离该流形，必须依靠 Phase 2 多步蒸馏与可学习 `mtp_loop_gates` 把额外计算转化为真正对准目标分布的概率提升。
2. **`K=7, R=3` 在 `BS=8 (M=64)` 的 MUSA 运行时限制记录**：`K7-1` 在 `BS=1, 2, 4`（$M \le 32$，已通过 `ruler.py` `C1=C2=C3=0.0`）稳定零错，但推到 `BS=8`（`verify` 每步 $M=64$）运行至第 2 波尾段时异步触发 `RuntimeError: MUSA error: unknown error`（`qwen_sparse_attn_backend.py:1587` 同步点报出 + `corrupted size vs. prev_size in fastbins`，与此前 `K=6, MAXM=8, BS=8` 报错特征一致，且日志显示 `QFNMX_LSA_AR max_bytes=245760`）。因此后续未微调及大 `BS` 测试建议控制单步 verify $M \le 32$（如 `K=3` 或 `BS <= 4`）或先在 $M=64$ 排查异步核错误后再放行。

---

## 5. Phase 2 BF16 蒸馏微调就绪检查清单

1. **纯 BF16 独立 MTP 权重就绪**：`/h/looped_mtp/qfn_mtp_bf16`（1,565 个 BF16 张量，`4.856 GiB`，含全部反量化 512 专家 + 共享专家 + 注意力 + HC + Fusion 参数，已去除量化配置），并已在 `L5` 完成 TP=2 推理与 `MUSA Graph` 全量捕获实测。
2. **模型与权重点契约就绪**：`Qwen4ExpModel` 已内建 BF16 可学习 `mtp_loop_gates` 参数，`Qwen4ExpForCausalLMMTP.load_weights` 同时兼容原版无 `mtp.mtp_loop_gates` 的权重与 Phase 2 蒸馏后保存 `mtp.mtp_loop_gates` 的权重。
3. **推荐微调与评测组合**：
   - **优先微调模式**：`--mtp-loop-mode dense_shared`（最小 $\Delta T_{\text{loop}}$，纯 Dense 且零 KV/MoE 开销，最契合 MTT S5000 带宽瓶颈）；并可并行消融 `ffn` 以验证表达力上限与耗时权衡。
   - **目标循环轮数与草稿步数**：微调后重点覆盖 $R \in \{1, 2, 3, 4\}$ 与 $K \in \{3, 4, 6\}$（兼顾 `BS=1` 最佳步数 $K=3/6$ 与避免跨入 `BS=2, M>8` 的 MoE 峭壁 $K=3$）。
4. **当前阻塞/前置依赖**：等待用户提供蒸馏训练数据，收到数据后即可直接启动 Phase 2 冻结主干 KL + 多步一致性蒸馏脚本训练 `mtp.layers.0` 与 `mtp.mtp_loop_gates`。
