# Phase 1 Baseline & Operator Profiling Report: Qwen-Flash-Next Looped MTP on MTT S5000 (MUSA TP=2)

- **Branch / Worktree**: `feat/looped-mtp` (`/root/lvllm/repos/xiaotu-sglang-looped-mtp`, based on `origin/master` `83e0f06`)
- **Hardware / Backend**: `2 × MTT S5000` (`MP31`, GPU 0–1, MUSA 5.2.0 + MCCL 2.4.0, container `qfn-looped-mtp` using `xiaotu/sglang-musa52:sgl52run-persist`)
- **Model**: `/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4` (`Qwen4ExpForConditionalGeneration` + 1-layer `Qwen4ExpForCausalLMMTP`)
- **Speculative Baseline**: `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`, `--cuda-graph-backend-decode full --cuda-graph-max-bs-decode 8`

---

## 1. Source Code & Launch Configuration Inventory

### 1.1 Model & Speculative Execution Paths

| Component | Local Worktree Path (`xiaotu-sglang-looped-mtp`) | Remote Runtime Path (`qfn-looped-mtp` -> `/h/sgl-musa-0516`) | Role |
|---|---|---|---|
| Target Backbone | [`src/python/sglang/srt/models/qwen4_exp.py`](../src/python/sglang/srt/models/qwen4_exp.py) | `/home/<remote-user>/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py` | 48-layer Qwen4-Exp hybrid GDN + QSA (`Qwen4ExpModel`, `Qwen4ExpAttentionDecoderLayer`, `Qwen4ExpLinearDecoderLayer`, `Qwen4ExpLayerExtensionMixin`) |
| NextN Draft Model | [`src/python/sglang/srt/models/qwen4_exp_mtp.py`](../src/python/sglang/srt/models/qwen4_exp_mtp.py) | `/home/<remote-user>/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp_mtp.py` | `Qwen4ExpForCausalLMMTP`: 1-layer `full_attention` NextN draft model (`self._mtp_input_fusion`, `self.model`, `self.lm_head`, `self.logits_processor`) |
| Speculative Scheduler / Worker | [`src/python/sglang/srt/speculative/eagle_worker_v2.py`](../src/python/sglang/srt/speculative/eagle_worker_v2.py) | `/home/<remote-user>/s5000/sgl-musa-0516/python/sglang/srt/speculative/eagle_worker_v2.py` | `draft()`, `draft_forward()`, `verify()`, `_draft_extend_for_decode()`, and `QFNMX_MTP_TIMER` instrumentation (lines 1377–1440) |
| Draft Decode Graph Runner | [`src/python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py`](../src/python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py) | `/home/<remote-user>/s5000/sgl-musa-0516/python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py` | Captures & replays `draft_forward` (`K - 1 = 2` MTP passes at `bs=1..8`) |
| Draft Extend Graph Runner | [`src/python/sglang/srt/speculative/eagle_draft_extend_cuda_graph_runner.py`](../src/python/sglang/srt/speculative/eagle_draft_extend_cuda_graph_runner.py) | `/home/<remote-user>/s5000/sgl-musa-0516/python/sglang/srt/speculative/eagle_draft_extend_cuda_graph_runner.py` | Captures & replays `_draft_extend_for_decode` (`1` MTP pass after verify at `bs=1..8`) |
| Spec Verify & Rejection Sampling | — (runtime tree) | `/home/<remote-user>/s5000/sgl-musa-0516/python/sglang/srt/speculative/eagle_utils.py` | Greedy (`verify_tree_greedy_func`) & non-greedy (`tree_speculative_sampling_target_only` / `top_k_renorm_prob` / `top_p_renorm_prob`) verification |

### 1.2 Launch Configuration & Checkpoint Structure

- **Launch script**: [`tools/looped_mtp/launch_p1_tp2_baseline.sh`](../tools/looped_mtp/launch_p1_tp2_baseline.sh) (derived from `tools/run52_qfn_w4_tp2_mtp3.sh`, adding `--mm-attention-backend sdpa` so the Dec 4 VL warmup in `sgl-musa-0516` uses SDPA instead of missing `flash_attn_func`).
- **Benchmark & Profiling script**: [`tools/looped_mtp/bench_p1_baseline.py`](../tools/looped_mtp/bench_p1_baseline.py) + fixed 8-prompt suite [`tools/looped_mtp/prompts_p1.json`](../tools/looped_mtp/prompts_p1.json) (3 `code`, 3 `math`, 2 `chat`; `<think>\n\n</think>\n\n` prefix to avoid unbounded CoT length).
- **TP=2 GPU Memory & Graph Footprint** (`p1_tp2_e2e.log`):
  - Target model: `34.92 GB / rank` (`TP0`, `TP1`)
  - Draft MTP model: `1.92 GB / rank` (`TP0`, `TP1`)
  - Captured MUSA Graphs (`bs=[1..8]`): Target Verify `0.68 GB` (`98` AR calls/step), Draft Decode `0.14 GB` (`6` AR calls/step), Draft Extend `0.26 GB` (`3` AR calls/step)
  - KV Pool: `1,016,128` tokens BF16 (`avail mem = 15.33 GB` post-capture)

#### Critical Checkpoint Architecture Finding (Pre-Phase 2)
Inspecting `model.safetensors.index.json` + safetensors headers of `Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4` reveals the exact composition of the single `mtp.layers.0` module (`1,518.07 MB` total before TP=2 sharding):

| Component | Tensors | Checkpoint Bytes | Dtype | Notes for Phase 2 Constraints #1 & #3 |
|---|---:|---:|---|---|
| `mtp.layers.0.mlp.experts.*` | 3,072 | `1,336.93 MB` | `U8` (MXFP4) | Existing 512 routed experts (`topk=10`) inside native `mtp.layers.0` |
| `mtp.layers.0.self_attn.*` | 9 | `102.89 MB` | `BF16` | Full QSA attention + indexer (`q/k/v/o_proj`, `q/k_norm`, `indexer.*`) |
| `mtp.*hyper_connection*` | 11 | `39.55 MB` | `BF16` | HyperConnection mixer & attn/mlp `GatedResidual` (`hc_count=4`) |
| `mtp.pre_fc_*` / `mtp.fc_*` | 5 | `28.86 MB` | `BF16` | Input embedding & HC hidden fusion (`fc_embedding`, `fc_hidden`) |
| `mtp.layers.0.mlp.shared_expert*` | 4 | `9.84 MB` | `BF16` | Dense shared expert (`gate/up/down_proj` + `shared_expert_gate`) |
| **Total `mtp.*`** | **3,101** | **1,518.07 MB** | — | Single-layer weights (`1.92 GB/rank` runtime footprint) |

Because `mtp.layers.0` already includes MXFP4 routed MoE + QSA full attention, **Phase 2 Looped MTP** must:
1. Reuse only this single existing `mtp.layers.0` weight set across all `R` loop iterations (no stacking additional layers, no adding new MoE routers — honoring Constraint #1), and
2. Explicitly ablate **full-layer weight-tied loops** vs **KV-cache-free / dense-only refinement loops** (e.g., skipping repeated QSA attention KV reads and/or routed MoE on iterations `r = 2..R`, or keeping dense `shared_expert` + HC + gated residual refinement — honoring Constraint #3).

---

## 2. Phase 1 Measured Results (Native `R=1`, `K=3` Steps, `draft_tokens=4`)

### 2.1 Smoke & Determinism Verification (`--mode smoke`, `max_new_tokens=32`)
- `temp=0.0` (`code_lru`, 2 consecutive runs): `det_match=True`, `completion_tokens=32`, `spec_verify_ct=11`, `gamma=2.909`, `accept_rate=0.667`
- `temp=0.6` (`math_numtheory`, `top_p=0.95`, `top_k=20`): `completion_tokens=32`, `spec_verify_ct=8`, `gamma=4.000`, `accept_rate=1.000` (confirms `sgl_kernel.tree_speculative_sampling_target_only` works on MUSA without error)

### 2.2 Clean E2E Baseline (`QFNMX_MTP_TIMER=0`, `max_new_tokens=256`, `ignore_eos=True`)

Raw artifact: [`tools/looped_mtp/results/p1_e2e_results.json`](../tools/looped_mtp/results/p1_e2e_results.json)

| Temp | BS | Waves × BS (Reqs) | Mean Accepted Length ($\gamma$) | Accept Rate | Agg Decode (`tok/s`) | Agg E2E (`tok/s`) | Per-Req Decode (`tok/s`) | Mean TPOT (`ms/tok`) | P50 / P90 TPOT (`ms`) | Mean TTFT (`ms`) | MUSA Graph `True` | Real Errors |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.0` | `1` | `8 × 1 (8)` | **3.215** | 0.741 | **63.40** | 56.40 | 63.40 | **15.77** | 15.27 / 18.61 | 517.1 | `100.0%` (`647/647`) | 0 |
| `0.0` | `2` | `4 × 2 (8)` | **3.272** | 0.757 | **95.87** | 87.21 | 47.94 | **19.28** | 18.45 / 21.69 | 582.5 | `100.0%` (`346/346`) | 0 |
| `0.0` | `4` | `2 × 4 (8)` | **3.246** | 0.750 | **100.69** | 92.65 | 25.17 | **36.34** | 35.84 / 39.14 | 1002.1 | `100.0%` (`187/187`) | 0 |
| `0.0` | `8` | `2 × 8 (16)` | **3.230** | 0.744 | **154.03** | 143.84 | 19.25 | **45.39** | 44.67 / 50.13 | 1102.2 | `100.0%` (`201/201`) | 0 |
| `0.6` | `1` | `8 × 1 (8)` | **3.039** | 0.681 | **54.64** | 51.14 | 54.64 | **18.30** | 18.42 / 21.81 | 339.2 | `100.0%` (`682/682`) | 0 |
| `0.6` | `2` | `4 × 2 (8)` | **3.127** | 0.713 | **87.30** | 80.21 | 43.65 | **21.67** | 20.61 / 24.92 | 576.4 | `100.0%` (`352/352`) | 0 |
| `0.6` | `4` | `2 × 4 (8)` | **3.122** | 0.706 | **90.76** | 85.22 | 22.69 | **40.05** | 41.00 / 42.64 | 864.5 | `100.0%` (`195/195`) | 0 |
| `0.6` | `8` | `2 × 8 (16)` | **3.175** | 0.726 | **147.33** | 141.63 | 18.42 | **48.11** | 48.07 / 53.67 | 726.7 | `100.0%` (`195/195`) | 0 |

#### `BS=1` Per-Category Breakdown (`256` tokens/prompt)

| Temp | Category (Prompts) | $\gamma$ | Accept Rate | Decode (`tok/s`) | Mean TPOT (`ms/tok`) |
|---:|---|---:|---:|---:|---:|
| `0.0` | `math` (3) | 3.507 | 0.839 | 68.96 | 14.50 |
| `0.0` | `code` (3) | 3.174 | 0.727 | 62.64 | 15.96 |
| `0.0` | `chat` (2) | 2.909 | 0.638 | 57.49 | 17.40 |
| `0.6` | `math` (3) | 3.444 | 0.816 | 62.29 | 16.05 |
| `0.6` | `code` (3) | 2.965 | 0.655 | 52.88 | 18.91 |
| `0.6` | `chat` (2) | 2.667 | 0.561 | 48.18 | 20.75 |

---

### 2.3 Stage Timing Breakdown (`QFNMX_MTP_TIMER=1`, `temp=0.0`, `max_new_tokens=128`)

In `K=3` NextN speculative decoding (`draft_tokens=4`), each speculative round consists of:
- `draft`: `K - 1 = 2` sequential MTP passes (`T_draft_single = T_draft / 2`)
- `verify`: 1 target model forward on `BS × 4` tokens (`T_verify`)
- `extend`: 1 `draft_extend` MTP pass on `BS × 4` tokens (`T_extend`)

Raw artifact: [`tools/looped_mtp/results/p1_prof_results.json`](../tools/looped_mtp/results/p1_prof_results.json)

| BS | Steady Steps | $T_{\text{draft}}$ (2 steps, med / p90) | $T_{\text{draft,1}}$ (single pass, med) | $T_{\text{verify}}$ (med / p90) | $T_{\text{extend}}$ (med / p90) | $T_{\text{tot}}$ (med / p90) | $T_{\text{draft,1}} / T_{\text{verify}}$ | Draft Round Share $(T_{\text{draft}}+T_{\text{extend}})/T_{\text{tot}}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | 35/37 | 5.80 / 6.14 ms | **2.90 ms** | **38.10** / 38.65 ms | 5.16 / 5.47 ms | **49.14** / 50.47 ms | **0.076** (`13.1×` smaller) | 22.3% |
| `2` | 37/39 | 6.14 / 6.31 ms | **3.07 ms** | **50.18** / 51.20 ms | 5.67 / 5.85 ms | **61.93** / 63.45 ms | **0.061** (`16.3×` smaller) | 19.1% |
| `4` | 32/34 | 6.47 / 6.66 ms | **3.24 ms** | **105.61** / 110.19 ms | 7.78 / 8.21 ms | **119.81** / 124.74 ms | **0.031** (`32.7×` smaller) | 11.9% |
| `8` | 33/35 | 6.98 / 7.21 ms | **3.49 ms** | **132.32** / 136.06 ms | 8.74 / 9.34 ms | **148.45** / 152.02 ms | **0.026** (`37.9×` smaller) | 10.6% |

### 2.4 Key MUSA & Operator Observations
1. **$T_{\text{draft,1}} \ll T_{\text{verify}}$ strongly confirmed**: Single-pass draft latency is only `2.90–3.49 ms` (`2.6%–7.6%` of `T_verify`), whereas target verify jumps from `38.10 ms` (`BS=1`, `M=4`) to `50.18 ms` (`BS=2`, `M=8`) and `105.61 ms` (`BS=4`, `M=16`).
2. **Why `BS=2 -> BS=4` jumps (`50.18 -> 105.61 ms`)**: Target verify processes `M = BS × 4` tokens. At `BS=4` (`M=16`), verify crosses the fast-path GEMV/TopK thresholds configured in `launch_p1_tp2_baseline.sh` (`QFNMX_FP8_GEMV_MAXM=4`, `QFNMX_QSA_TOPK_MAXM=8`) and moves into larger GEMM/MoE paths, keeping per-token decode efficiency heavily bound by verify count — making higher $\gamma$ even more valuable at `BS=4, 8`.
3. **MUSA Graph & QSA MTP Index Sharing**: All three graphs (`target verify`, `draft decode`, `draft extend`) captured and replayed cleanly (`musa_graph_true=100.0%`, `ERR_COUNT=0`). Notice `QSA MTP index sharing` is enabled (`draft_decode` reuses `draft_extend` top-k indices for `mtp.layers.0`).
4. **Benign `hc_fused_musa` fallback logged**: Both `target` and `draft` log `[QFNMX] fused norm/combine fallback: No module named 'sglang.kernels.ops.layernorm.hc_fused_musa'` during eager warmup/capture. While graph capture absorbs kernel launch overhead, fused HC norm/combine kernels remain an optimization candidate for Phase 3 if HC ops show non-trivial share inside looped iterations.

---

## 3. Theoretical Loop-Round Upper Bound $R_{\max}$ & Break-Even Analysis

Let one baseline (`R=1`) speculative round take $T_{\text{tot}}(1)$ and accept $\gamma_1$ tokens on average (baseline time per token $T_{\text{tot}}(1)/\gamma_1$). For an internal loop count $R$ adding $\Delta T_{\text{loop}}$ per MTP forward call across $n_{\text{calls}} \in \{K-1, K\}$ calls per round, the net speedup condition over `R=1` is:

$$\gamma_{\text{req}}(R) = \gamma_1 \cdot \left(1 + \frac{(R - 1) \cdot n_{\text{calls}} \cdot \Delta T_{\text{loop}}}{T_{\text{tot}}(1)}\right), \qquad R_{\max} = 1 + \frac{\left(\frac{K+1}{\gamma_1} - 1\right) \cdot T_{\text{tot}}(1)}{n_{\text{calls}} \cdot \Delta T_{\text{loop}}}$$

Two cost models are tabulated below for $K = 3$ (`max_gamma = 4.0`):
- **Conservative (`Full, K=3`)**: every internal loop re-runs the full MTP layer across all $K=3$ calls (`2` in draft + `1` in draft_extend), $\Delta T_{\text{loop}} = T_{\text{draft,1}}$.
- **Optimistic (`Dense-Refinement, 0.5x`)**: internal loops `r=2..R` skip `lm_head` projection/sampling and QSA KV re-read (only HC + dense/shared refinement), $\Delta T_{\text{loop}} = 0.5 \cdot T_{\text{draft,1}}$.

| Temp | BS | $\gamma_1$ | $R_{\max}$ (Full, `K=3`) | $R_{\max}$ (Dense `0.5x`) | Break-even $\gamma_{\text{req}}(R=2)$ (Full / Dense) | Break-even $\gamma_{\text{req}}(R=3)$ (Full / Dense) | Break-even $\gamma_{\text{req}}(R=4)$ (Full / Dense) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.0` | `1` | 3.215 | **2.38** | **3.76** | 3.784 / 3.500 | 4.354* / 3.784 | 4.923* / 4.069* |
| `0.0` | `2` | 3.272 | **2.50** | **3.99** | 3.758 / 3.515 | 4.245* / 3.758 | 4.731* / 4.001* |
| `0.0` | `4` | 3.246 | **3.87** | **6.74** | 3.509 / 3.377 | 3.771 / 3.509 | 4.034* / 3.640 |
| `0.0` | `8` | 3.230 | **4.38** | **7.76** | 3.458 / 3.344 | 3.686 / 3.458 | 3.914 / 3.572 |
| `0.6` | `1` | 3.039 | **2.79** | **4.57** | 3.577 / 3.308 | 4.115* / 3.577 | 4.653* / 3.846 |
| `0.6` | `2` | 3.127 | **2.88** | **4.76** | 3.592 / 3.359 | 4.057* / 3.592 | 4.522* / 3.824 |
| `0.6` | `4` | 3.122 | **4.47** | **7.94** | 3.375 / 3.248 | 3.628 / 3.375 | 3.881 / 3.501 |
| `0.6` | `8` | 3.175 | **4.68** | **8.37** | 3.399 / 3.287 | 3.623 / 3.399 | 3.847 / 3.511 |

*\* Exceeds the `K=3` ceiling (`max_gamma = 4.0`): break-even is impossible unless `K` is increased.*

### Key Strategic Takeaway for Phase 2 & Phase 3
1. **Why `K=3` saturates early at `BS=1,2`**: With `K=3`, baseline $\gamma_1 \approx 3.04\text{–}3.27$ already captures ~75%–82% of the `4.0` ceiling (especially `math` at `3.51/4.0`). Under `K=3`, only `BS=4, 8` (and `BS=1, 2` at `R=2` or lightweight `Dense 0.5x`) have numerical headroom to amortize extra loops.
2. **Why `K ∈ {4, 6, 8}` (Phase 3) unlocks Looped MTP**: Increasing draft steps to `K=5, 6, 8` raises the $\gamma$ ceiling to `6..9` tokens/step, while raising `T_draft` linearly; if Looped MTP boosts per-step acceptance `p` (reducing compounding decay $p^k$ at steps 4–8) with low per-loop cost ($\Delta T_{\text{loop}} \ll T_{\text{draft,1}}$ via KV-cache-free dense/shared refinement), end-to-end `tok/s` gain becomes favorable even at `BS=1, 2` and strongly favorable at `BS=4, 8`.

---

**Phase 1 Acceptance Status**: Complete. GPUs 0–3 are released (`0 MiB` used; GPU 4 `qwen4-s5000-gpu4` untouched). Ready for user sign-off before proceeding to Phase 2 (Looped NextN implementation & lightweight distillation).
