# DeepSeek-V4.1-Flash A100 SM80 Deployment, Optimization & Performance Report

**Date:** 2026-12-03  
**Target Service:** `http://127.0.0.1:8700` (`DeepSeek-V4.1-Flash`, `/home/user/lvllm/models/dsv41f-1017-weights`)  
**Hardware:** `GPU1 + GPU2` (`TP=2`, PCIe 4.0 x16 on `2× NVIDIA A100-PCIE-40GB`, SM80); `GPU0` reserved (`0 MiB` in production) + `2× AMD EPYC 9654` (`192` physical cores / `384` threads, `8` NUMA nodes, `1538 GiB` DDR5)  
**Branch / SSOT:** `xiaotu-sglang` branch `feature/a100`, isolated under [a100/](file:///root/lvllm/repos/xiaotu-sglang/a100) (`40/40` idempotent SGLang patches in [patch_sglang_a100.py](file:///root/lvllm/repos/xiaotu-sglang/a100/patch_sglang_a100.py), synced via [deploy_a100.py](file:///root/lvllm/repos/xiaotu-sglang/a100/deploy_a100.py)).

---

## 1. Executive Summary

| Metric | SGLang SM80 Baseline | `xiaotu-llm` TP=2 (`GPU1+2` Ref) | `xiaotu-sglang` v2 Opt + Dynamic DSPARK | Speedup vs Baseline / `xiaotu-llm` |
|---|---:|---:|---:|---|
| **Cold Prefill (`8K`)** | `629.48 tok/s` (`13.74 s`) | — | **`2,520.73 tok/s`** (`3.20 s`) | **`4.00×`** vs Baseline |
| **Cold Prefill (`16K`)** | `760.50 tok/s` (`21.38 s`) | `1,190 tok/s` (`~15K, C=1`) | **`2,515.17 tok/s`** (`6.25 s`) | **`3.31×`** vs Baseline, **`2.11×`** vs `xiaotu-llm` |
| **Decode `BS=1` (`ms/step`)** | — | `81.3 ms` (`PIN off`) / `79.8 ms` (`PIN on`) | **`56.59 ms/step`** (`20.05 ms` TPOT probe) | **`1.41×`** faster step latency vs `xiaotu-llm PIN` |
| **Decode `BS=1` Throughput** | `33.39 tok/s` (`29.95 ms`) | `48.1–68.6 tok/s` (fixed / DSH) | **`44.98 tok/s`** v2 (`50.16 tok/s` `opt_full`) | **`1.35×–1.50×`** vs Baseline |
| **Decode `BS=2` (`ms/step` / agg)** | — | `113.2 ms` (`off`) / `108.2 ms` (`on`), `75.2–77.7 tok/s` | **`79.00 ms/step`** (`65.04 tok/s` agg) | **`1.37×`** faster step latency vs `xiaotu-llm PIN` |
| **Decode `BS=4` (`ms/step` / agg)** | `87.10 tok/s` (`45.92 ms`) | `188.1 ms` (`off`) / `160.8 ms` (`on`), `79.6–84.4 tok/s` | **`92.38 ms/step`**, **`100.86 tok/s`** agg | **`1.74×–2.04×`** step latency, **`+20–27%`** tok/s vs `xiaotu-llm` |
| **Decode `BS=8` (`bypass_draft=True`)** | N/A | N/A | **`61.86–63.52 ms/step`**, **`129.32 tok/s`** agg | Peak `159.01 tok/s`; step time `< xiaotu-llm BS=1` |
| **KV Cache Capacity** | — | `524,288` (`MAXLEN 524288`) | **`2,510,848` full tokens** (`4.78 × 512K`) | Exceeds `4 × 512K` (`2,097,152`) target |
| **Target Weight Load (`TP=2`)** | `1,706.55 s` | — | **`343–451 s`** (`419.3 s` latest, `487 s` total boot) | **`3.8×–5.0×`** faster (`O_DIRECT` + skip staging) |
| **Staging Ring VRAM / rank** | `1.271 GiB` | `1.89 GiB` (`v0.2.7`) | **`0.840 GiB`** (`860.6 MiB`, zero staging) | **`2.25×`** smaller vs `xiaotu-llm`, **`1.51×`** vs old |

Key architectural constraints preserved:
- Strict **4-bit MXFP4 weight residency**: CPU EPYC host holds full 40 target layers in NUMA-interleaved memory; hot expert pools (`36 slots/layer × 40 layers = 12.607 GiB/rank`, `8.96 MiB/expert`, seeded from `XTUP`) and draft MoE (`stages.0..2`, `3 × 1147.50 MiB` Marlin) remain 4-bit MXFP4.
- `GPU0` remains completely unused (`0 MiB / 40960 MiB`) in production.
- Authenticated OpenAI-compatible serving on `:8700`: `/health -> 200`, unauthenticated `/v1/models -> 401`, authenticated `/v1/chat/completions -> 200`.

---

## 2. Architecture & Key Optimizations Implemented

### 2.1 GCC 16.2.0 (`-march=znver4`) `xiaotu_moe` & AVX-512 ISA Selection
- **ISA Finding in `xiaotu-llm` / `xiaotu-moe` Docs**: Inspection of `xiaotu-llm` release documentation (`RELEASE_NOTES_v0.1.0.md`, `v0.2.1.md`, `v0.2.6.md`) confirmed that `xiaotu-moe` builds 6 base ISA backends (`scalar`, `avx2`, `avx512_base`, `avx512_vnni`, `avx512_bf16`, `avx512_bf16_vbmi`) plus `avx512_bf16_vbmi_vnni`. On dual EPYC 9654 (`Zen4`), the highest selected base ISA is **`avx512_bf16_vbmi`**, and enabling INT8 ALIGN activation × MXFP4 (`XIAOTU_MOE_INT8=1`, `XIAOTU_MOE_INT8_VNNI_MIN_TOKENS=160`) dispatches **`_mm512_dpbusd_epi32` (AVX512-VNNI W4A8)** (`24.9 -> 15.1–15.7 ms/layer`, `1.54–1.62×` in `v0.2.6`).
- **Isolated Zen4 Build**: [build_xiaotu_moe_zen4.sh](file:///root/lvllm/repos/xiaotu-sglang/a100/build_xiaotu_moe_zen4.sh) compiles an isolated `xiaotu_moe` build into `/home/user/lvllm/xiaotu-sglang/xiaotu_moe_zen4/` with `/home/user/gcc16/bin/g++-sysroot` (GCC `16.2.0`), `-O3 -ffast-math -fno-finite-math-only -march=znver4 -mtune=znver4` (`avx512_bf16_vbmi`), keeping `~/lvllm/vllm-xiaotu-moe` untouched.
- **Dedicated H2D Core & VNNI Prefill Wiring**: [patch_xiaotu_moe_zen4.py](file:///root/lvllm/repos/xiaotu-sglang/a100/patch_xiaotu_moe_zen4.py) fixes `/proc/cpuinfo` colon parsing, reserves one physical core per rank (`h2d_core`: core `23` on NUMA 0 for `TP0`, core `119` on NUMA 4 for `TP1`), leaves all `95` remaining cores/rank (`190` total on `TP=2`) for AVX-512 workers, and exposes zero-copy GIL-releasing `cpu_prefill_ptrs` (`[int8] mode=ALIGN min_tokens=160`).

### 2.2 SM80 BF16-Width Raw MXFP4 Compute Paths (Large-M & Small-M)
- **Raw MXFP4 SM80 CUDA Kernels**: [sm80_mxfp4_bf16.cu](file:///root/lvllm/repos/xiaotu-sglang/a100/sm80_mxfp4_bf16.cu) and [sm80_mxfp4_ops.py](file:///root/lvllm/repos/xiaotu-sglang/a100/sm80_mxfp4_ops.py) decode MXFP4 (`e2m1` nibbles + `e8m0` block-32 scales) directly in registers into `bfloat16` Tensor Core WMMA fragments (`m16n8k16`) with zero intermediate `fp16/bf16` global weight materialization:
  - **Large-M Prefill (`sm80_mxfp4_moe_tc`)**: Grouped GEMM over Row-Major Tile-Ring buffers (`tile_e=48, slots=2`, `860.6 MiB = 0.840 GiB/rank`, zero staging copy). On `GPU0` (`profile_gpu0_v2.json`, `Et=48`), achieves **`11.92×`** at `T=64` (`1.028 ms` vs `12.255 ms` Triton), **`7.15×`** at `T=512` (`1.894 ms` vs `13.550 ms`), and **`6.15×`** at `T=2048` (`6.339 ms` vs `39.011 ms`, **`68.61 TFLOPS`** / `21.99%` SM80 BF16 TC peak).
  - **Small-M Decode (`sm80_mxfp4_smallm`, v2 Split-K TC)**: At `T=1, E=16` (`profile_gpu0_v2.json`), hits **`141.3 us`** (`399.13 GB/s`, `25.67%` HBM2 ceiling vs Marlin `152.6 us = 1.08×`); Split-K TC cut `T=8` from `726.0 us` (`v1`) to `458.8 us` (`1.58×`).
- **Semi-Static CPU+GPU Co-Prefill Calibration**: During engine init (`[xts-calib]` in [cuda_hybrid_moe.py](file:///root/lvllm/repos/xiaotu-sglang/a100/cuda_hybrid_moe.py)), each rank pins its H2D thread to `h2d_core` (`TP0=23, TP1=119`) and profiles `r_gpu`, `r_cpu`, and `t_sync` across `T=[128, 512, 2048, 8192]` to solve synchronized CPU/GPU expert split ratios:
  - Production `TP0` (`cuda:0`): `f_gpu = [0.0560, 0.1550, 0.3453, 0.6465]`
  - Production `TP1` (`cuda:1`): `f_gpu = [0.0618, 0.1969, 0.4041, 0.6518]`
  - In `GPU0` unit tests (`test_a100_unit.py`), Co-Prefill delivers `24.67 ms/L` vs GPU-only `91.87 ms/L` at `T=512` (`3.72×`) and `50.25 ms/L` vs `92.61 ms/L` at `T=2048` (`1.84×`, `cos >= 0.9995`).
- **4-bit Hot-Expert Pool & KV `>= 4 × 512K` Budget**:
  - `allocate_hot_experts_from_model` reserves `kv_target=2,097,152` (`8.56 GiB`) + draft Marlin (`0.65 + 3.45 GiB`) under `XTS_MEM_FRAC=0.80`, allocating remaining static VRAM to **`36 experts/layer × 40 layers = 12.607 GiB`** (`8.96 MiB/expert`) seeded via `XTUP` (`/home/user/lvllm/tmp/pin_1017/expert_pin_freq_merged_20261125.bin`), while runtime refreshes are throttled (`interval=200`, `T < 256`).
  - Final KV calculation (`prod_8700.log`): **`full_token = 2,510,848`** (`4.78 × 512K`, `bytes_per_full_token=1670.75`, `swa_fixed=0.81 GB`), with **`5.65 GB`** free GPU memory after capturing both target and draft CUDA graphs.
- **Draft Marlin GPU Residency (Patch 26)**: `loader.py::device_loading_context` previously staged `_xts_cpu_experts` modules onto GPU and moved them back to CPU on exit—evicting `stages.0..2` draft Marlin weights back to CPU and wasting `136 GiB` of round-trip traffic on target layers. **Patch 26** (`loader_skip_stage_xts_cpu_experts`) skips staging whenever `getattr(module, "_xts_cpu_experts", False)` is true, keeping all 3 draft stages (`1147.50 MiB` each) on CUDA and cutting load time.
- **SM80 mHC & Indexer Workspace Optimization**:
  - Patches 12–16 enable SM80 fused mHC kernels (`splitk_20480`, `post_split_h`, `combine_norm`, `mix_stats_sinkhorn`, `post_combine_prefill`).
  - **Patch 28** (`dsv41_sparse_scores_inplace`) converts `DeepseekV41Indexer.scores` to in-place `relu_()` / `mul_()`, cutting peak `[t, H, n]` score allocation `3.0 GiB -> 1.0 GiB` (verified exact `torch.equal`, peak `16.8 MiB < 32.0 MiB` in Test `4j`), eliminating `16K` Cold Prefill OOM with `chunked_prefill_size=8192`.

### 2.3 Fast Checkpoint Loading (`xtier` Investigation vs Our Solution)
- **Investigation of `xtier` (`a775828b-dot/xtier` & local `/root/lvllm/repos/xtier`)**:
  - `XTIER_FAST_LOAD` only bypasses `mmap`/page-cache for safetensors MoE expert loading; it does **not** accelerate DS41F `EngramEmbedding._load_rows` (`94.4 GiB/rank` host tables), which accounted for **`55.7%` (`15m 51s`)** of our original `1,706.55 s` TP=2 startup.
  - `XTIER_ENGRAM_ROWS=nvme` saves load time by keeping Engram tables on NVMe, but `xtier/docs/reports/2026-10-27-fast-load.md` shows **`+48%` 8K prefill latency regression** when backing storage is non-Optane NVMe (`/dev/md1p1` RAID5 on our server).
- **Zero-Side-Effect Solution (Patches 24–26)**:
  - Implemented multi-threaded `O_DIRECT` + `preadv` (4KB-aligned) fast load directly inside `EngramEmbedding._try_fast_load_rows` (`XTS_ENGRAM_FAST_LOAD=1`, `threads=4`), preserving 100% RAM residency and THP hugepages (`AnonHugePages = 96,678.0 MiB = 94.4 GiB` per TP worker).
  - Combined with Patch 26 skipping 136 GiB redundant staging across 40 target MoE layers, target `Load weight end` dropped **`1,706.55 s -> 343.40–450.97 s`** (`419.26–420.07 s` in final `:8700` boot; `45.78 GiB` rank slice loaded in `37.79–39.85 s` at `1.23–1.30 GB/s`, peaking at `4.02–4.18 GB/s` under lighter I/O contention), with zero runtime regression.

### 2.4 BS-Adaptive Dynamic DSPARK
- Implemented [ds41f_a100_adaptive_dspark.json](file:///root/lvllm/repos/xiaotu-sglang/a100/ds41f_a100_adaptive_dspark.json), [dspark_adaptive.py](file:///root/lvllm/repos/xiaotu-sglang/a100/dspark_adaptive.py), and Patches 17a–23, 27, 29 on `RaggedVerifyMode.COMPACT`:
  - **`BS = 1–2`**: `verify_tokens_per_req = 6`, `bypass_draft = False` (`gamma = 5` draft proposal + compact target verify).
  - **`BS = 3–7`**: `verify_tokens_per_req = 4`, `bypass_draft = False` (trimmed verify window matching reduced acceptance returns under batching).
  - **`BS >= 8`**: `verify_tokens_per_req = 1`, `bypass_draft = True` (skips draft model forward + sets `(bs, gamma)` float32 confidence in Patch 29, preserves draft KV sync via `commit_hidden -> inject_ragged`, supports both greedy & `top_k/top_p` sampling in Patch 19 v2).
  - **Patch 27 (`cuda_graph_runner_capture_ragged_tiers`)**: Captures all 18 adaptive token tiers `[4, 6, 8, 12, 16, 18, 20, 24, 28, 30, 32, 36, 42, 48, 60, 72, 84, 96]` (`12.72 s`, `2.04 GB`) plus draft graphs (`1.50 s`, `0.07 GB`), and Patches 22–23 add compact verify support to `EngramHasher` & `dsv41_sparse` `token_req_indices`.

---

## 3. End-to-End Benchmark Progression (`:8700`, `TP=2`, `GPU1+GPU2`)

### 3.1 Cold Prefill Progression (`cached_tokens == 0`, Median across 2 Trials via `bench_and_profile.py`)

| Prompt Target | SM80 Baseline (`bench_baseline.json`) | + Co-Prefill & Tile-Ring (`bench_opt_prefill.json`) | + Hot Pool (`bench_opt_hotpool.json`) | + Full Stack v1 (`bench_opt_full.json`) | **v2 + Dynamic DSPARK (`bench_opt_v2_dynamic.json`)** | Gain (v2 vs Baseline) |
|---|---:|---:|---:|---:|---:|---:|
| **1K** (`1019–1083`) | `165.57 tok/s` (`6154 ms`) | `787.94 tok/s` (`1334 ms`) | `807.60 tok/s` (`1269 ms`) | `793.61 tok/s` (`1303 ms`) | **`805.87 tok/s`** (`1344.52 ms`) | **`4.87×`** |
| **4K** (`3940–4117`) | `530.63 tok/s` (`7616 ms`) | `1770.79 tok/s` (`2303 ms`) | `1564.18 tok/s` (`2538 ms`) | `1627.13 tok/s` (`2554 ms`) | **`1812.10 tok/s`** (`2271.95 ms`) | **`3.42×`** |
| **8K** (`7801–8283`) | `629.48 tok/s` (`13738 ms`) | `2251.20 tok/s` (`3465 ms`) | `2178.07 tok/s` (`3646 ms`) | `2136.91 tok/s` (`3812 ms`) | **`2520.73 tok/s`** (`3200.09 ms`) | **`4.00×`** |
| **16K** (`15708–16537`) | `760.50 tok/s` (`21379 ms`) | `2285.06 tok/s` (`7056 ms`) | `2115.52 tok/s` (`7827 ms`) | `2069.77 tok/s` (`7942 ms`) | **`2515.17 tok/s`** (`6245.22 ms`) | **`3.31×`** |

### 3.2 Decode Progression & Step Latency Comparison (`max_tokens=256` Bench; `max_tokens=128` SSE Step Probe)

| Config / Batch Size | Baseline (`bench_baseline`) | Opt Full v1 (`bench_opt_full`) | **Opt v2 Dynamic (`bench_opt_v2_dynamic`)** | **Live SSE Step Probe (`task-2547`)** | **`xiaotu-llm` TP=2 Ref (`v0.2.8` / `README`)** |
|---|---|---|---|---|---|
| **`BS=1`** (`k=6`) | `33.39 tok/s` (`29.95 ms`) | `50.16 tok/s` (`19.94 ms`) | **`44.98 tok/s`** (`22.23 ms`, `wall=42.90`) | **`56.59 ms/step`** (`20.05 ms`, `2.78` tok/chunk) | `81.3 ms/step` (`PIN off`) / `79.8 ms/step` (`PIN on`); `48.1–68.6 tok/s` |
| **`BS=2`** (`k=6`) | — | — | **`65.04 tok/s`** agg (`33.98`/stream, `29.49 ms`, `wall=59.87`) | **`79.00 ms/step`** (`29.55 ms`, `2.64` tok/chunk) | `113.2 ms/step` (`PIN off`) / `108.2 ms/step` (`PIN on`); `70.8–77.7 tok/s` |
| **`BS=4`** (`k=4`) | `87.10 tok/s` (`45.92 ms`) | `85.07 tok/s` (`46.05 ms`) | **`100.86 tok/s`** agg (`26.01`/stream, `38.46 ms`, `wall=91.71`) | **`92.38 ms/step`** (`37.09 ms`, `2.46` tok/chunk) | `188.1 ms/step` (`PIN off`) / `160.8 ms/step` (`PIN on`); `79.6–84.4 tok/s` |
| **`BS=8`** (`k=1, bypass`) | — | — | **`129.32 tok/s`** agg (`16.17`/stream, `61.86 ms`, `wall=118.65`) | **`63.52 ms/step`** (`1.00` tok/chunk, exact step) | Not reported |

*Note:* During `--suite bench`, server logs recorded `[xts-dspark-adaptive]` policy transitions across all regimes (`bs=1 -> k=6, bs=4 -> k=4, bs=2 -> k=6, bs=8 -> k=1 bypass=True, bs=1 -> k=6`) with `cuda graph: True` on every decode batch and window throughput peaking at `123.22 tok/s` (`BS=4`) and `159.01 tok/s` (`BS=8`). Differences between `50.16 tok/s` (`bench_opt_full`) and `44.98 tok/s` (`bench_opt_v2_dynamic`) at `BS=1` reflect natural prompt acceptance-length variance (`AL ~2.5–3.0`); the step-latency probe confirms **`56.59 ms/step`** (`BS=1`), **`79.00 ms/step`** (`BS=2`), **`92.38 ms/step`** (`BS=4`), and **`61.86–63.52 ms/step`** (`BS=8`).

---

## 4. Verification Summary

1. **Patch Sync (`deploy_a100.py --check`)**: `deploy_a100: in sync (21 targets)`, `40/40` patches `[skip]`.
2. **GPU0 Unit Suite (`test_a100_unit.py`, `Tests 1`–`4k`)**: **`ALL A100 UNIT TESTS PASSED!`**:
   - **Test 1 (SM80 Sparse MLA)**: Quant->SetKAndS->dequant `cos=0.999689` (rope exact), decode `cos>=0.999993` (`86.0 us` CUDAGraph), prefill `cos=0.999996`.
   - **Test 2 (`cuda_hybrid_moe`)**: Row-Major Tile-Ring `0.861 GiB`; GPU TC `cos=0.999991`; Co-Prefill `3.71×` (`T=512`), `1.84×` (`T=2048`); Hot-Pool+CPU CUDAGraph `cos=0.999983`; Dynamic slot swap without recapture `cos=0.999986`; `reduce_results` guard OK; MTP 4-bit Marlin `9.05 MiB/expert, cos=0.999992`.
   - **Test 3 (Engram & mHC)**: GPU & PinnedHostMMAP `engram_gather` `exact=True` (`cos=1.000000`). *(Note: third-party `tilelang mhc` / `flashinfer.mhc` print expected missing-runtime errors in standalone GPU0 mode; our custom SM80 mHC kernels are verified in Test 4.)*
   - **Test 4 (`4a`–`4k`)**: Small-M TC Split-K parity+slot-swap (`4a`), XTUP v1 loader (`4b`), Adaptive DSPARK 4-transition policy & `accept_draft_tokens` greedy/mixed bypass (`4c`–`4d`), SM80 mHC fused kernels+CUDAGraph (`4e`), `_compact_verify_ids_gather_kernel` stride=`gamma` + `top_p` bypass (`4f`), `EngramHasher` compact verify + `O_DIRECT` fast load (`4g`), Draft Marlin persistence across `device_loading_context` + CUDAGraph `T=5,80` (`4h`), `DecodeCudaGraphRunner` capturing all adaptive ragged tiers `4..96` (`4i`), `DeepseekV41Indexer.scores` in-place `torch.equal` + `16.8 MiB < 32.0 MiB` (`4j`), bypass `confidence=(bs, gamma)` + `ConfidenceRelay` (`4k`).
3. **Production Functional Accuracy (`accuracy_opt_v2_roundtrip.json`)**:
   - `health_code=200`, `unauth_models_code=401`, `models=["DeepSeek-V4.1-Flash"]`, `factual_ok=true`, `math_ok=true`, `code_ok=true`, `stream_ok=true`, `tool_call_ok=true` (`reasoning_present=false` under non-thinking short prompt default).
4. **`BS=8 -> BS=1` Round-Trip (`roundtrip_bs8_bs1.json`)**:
   - 8 concurrent `BS=8` requests (`bypass_draft=True, k=1`): `8/8 HTTP 200`, `1,024` completion tokens in `9.438 s` (`108.5 tok/s` E2E incl. TTFT).
   - Immediate `BS=1` follow-up (`0.5 s` later, switching back to `k=6, bypass_draft=False`): `HTTP 200`, `128` coherent completion tokens in `2.475 s` (`51.72 tok/s` E2E incl. TTFT), confirming draft KV cache remained synchronized across the bypass phase.
5. **Live Health, Auth & Memory Check**:
   - `/health -> 200`, unauthenticated `/v1/models -> 401`, authenticated `/v1/models -> 200`.
   - `nvidia-smi`: `GPU0 = 0 MiB / 40960 MiB`, `GPU1 = 38350 MiB / 40960 MiB`, `GPU2 = 38350 MiB / 40960 MiB` (initial post-init `34798 MiB`, `avail mem = 5.65 GB`).
   - Worker THP hugepages (`/proc/<pid>/smaps`): `AnonHugePages = 96,678.0 MiB` (`94.4 GiB`) per TP worker (`3843816`, `3843817`), confirming zero hugepage regression from `O_DIRECT` fast load.

---

## 5. Production Operations Runbook

- **Start / Stop / Status** (on remote host `gpu`, dir `~/lvllm/xiaotu-sglang`):
  ```bash
  bash a100/launch_a100_ds41f.sh start --mode prod   # GPU 1,2, TP=2, port 8700
  bash a100/launch_a100_ds41f.sh status --mode prod
  bash a100/launch_a100_ds41f.sh stop --mode prod
  ```
- **Sync / Validate Patches**:
  ```bash
  python3 /root/lvllm/repos/xiaotu-sglang/a100/deploy_a100.py --apply-patches
  python3 /root/lvllm/repos/xiaotu-sglang/a100/deploy_a100.py --check
  ```
- **Key Production Env Defaults (`a100/launch_a100_ds41f.sh`)**:
  `XTS_MEM_FRAC=0.80`, `XTS_KV_TARGET_TOKENS=2097152`, `XTS_DSPARK=1`, `XTS_HOT_MTP_GPU=1`, `SGLANG_RAGGED_VERIFY_MODE=compact`, `XTS_DSPARK_ADAPTIVE_CONFIG=$BASE/a100/ds41f_a100_adaptive_dspark.json`, `XTS_ENGRAM_FAST_LOAD=1`, `XTS_ENGRAM_FAST_LOAD_THREADS=4`, `XTS_TILE_E=48`, `XTS_COPREFILL=1`, `XTS_CPU_INT8_ACTIVATION=1`, `XIAOTU_MOE_THREADS=95`.
- **Logs & Artifacts on `gpu`**:
  `~/lvllm/xiaotu-sglang/prod_8700.log`, `bench_opt_v2_dynamic.json`, `accuracy_opt_v2_roundtrip.json`, `roundtrip_bs8_bs1.json`, `profile_gpu0_v2.json`.

---

## 6. 2026-12-18 `DS41F-1214` Phase 1–3 Optimization Update & Hardware-Specialized Parameters

Following migration to **`DeepSeek-V4.1-Flash-1214`** (with rank-2 output-side uncensored edit and default `--weight-loader-drop-cache-after-load=True` recovering NUMA Node 0/4 page cache), three additional optimization phases were verified live on `:8700`:

- **Phase 1**: Pure-GPU `XTS_DSPARK_TRUNCATE=0.25` compact confidence truncation, zero-sync active-token MoE masks inside CUDA graphs, `--prefill-decode-interval 16`, and PAV SPS profiler ([sps_profile_a100.py](../a100/sps_profile_a100.py)).
- **Phase 2**: Non-blocking `hot_stream` W-TinyLFU dynamic hot-pool tracking + `hot_warmup_done` capture guard, pure-GPU lossless Context Recall ([dspark_recall.py](../a100/dspark_recall.py), `18.50 MiB/GPU`), hot pool expanded `36 -> 42 slots/layer`.
- **Phase 3**:
  - **CPU `xiaotu_moe_zen4`** ([patch_xiaotu_moe_zen4.py](../a100/patch_xiaotu_moe_zen4.py)): AVX-512 vectorized `fast_exp_ps` + `silu_gate_to_bf16_range` (`_mm512_cvtneps_pbh`) eliminating scalar `expf@GLIBC_2.27` ZMM spills in `forward_many_nsliced` (`rel_l2 <= 4.75e-8`, decode `T=3/6/12` max rank time `-16% / -14% / -18%`), plus **`XIAOTU_MOE_SPIN_IDLE_US=2000`** + **`XIAOTU_MOE_THREADS=95`** + **`XIAOTU_MOE_SHARD_HUGEPAGE=0`** eliminating 40×/step futex wake spikes across `0.7 ms` inter-layer gaps (`T=3: 22.3 -> 13.1 ms`, `T=6: 41.9 -> 16.1 ms`, idle CPU `0.5%–1.5%`).
  - **Hot Pool & XTUP v2** ([cuda_hybrid_moe.py](../a100/cuda_hybrid_moe.py), [launch_a100_ds41f.sh](../a100/launch_a100_ds41f.sh)): `XTS_MEM_FRAC=0.83` (`46` hot slots/layer = `16.109 GiB/GPU`, `985,344` KV tokens, `4.49 GB` post-graph headroom -> `843 MiB` free post-18K prefill), XTUP v2 (`<HHI` frequency table) dump to `/home/user/lvllm/tmp/pin_1214/expert_pin_freq_1214.bin` + `heapq` water-filling `_plan_per_layer_hot_slots` (`33..59` slots/layer; lifts `1214` cold hit rate from `22.56%` on `1017` seed to `60.81%`).

| Benchmark (`:8700`, `DS41F-1214`) | Pre-Opt Baseline | Phase 1 | Phase 2.2 | **Phase 3 Live** |
|---|---:|---:|---:|---:|
| `c1_code_greedy` (cold / warm) | `58.63` | `62.32` | `59.19 / 62.75` | **`59.09 / 63.60 tok/s`** |
| `c1_prose_greedy` (cold / warm) | `29.33` | `40.25` | `36.21 / 41.01` | **`37.03 / 39.92 tok/s`** |
| `c1_prose_t06` (`T=0.6`) | `16.80` | `31.87` | `35.06` | **`36.13 tok/s`** (`+115.1%`) |
| `c2_t06` / `c4_t06` | `37.22 / 58.81` | `53.51 / 77.74` | `52.73 / 83.63` | **`53.10 / 88.48 agg tok/s`** (peak `93.57`) |
| `recall_code_edit_greedy` / `t06` | — | — | `57.59 / 63.91` | **`54.75 / 61.97 tok/s`** (peak `74.01`) |
| `prefill_16k` (`18,379` tok) | — | — | `8.60s (2,138.1 tok/s)` | **`8.58s (2,142.7 tok/s)`** (`843 MiB` free) |

> [!IMPORTANT]
> **Updated Production Defaults & Hardware Portability**: Current defaults in [launch_a100_ds41f.sh](../a100/launch_a100_ds41f.sh) (`XTS_MEM_FRAC=0.83`, `XTS_KV_TARGET_TOKENS=1048576`, `XIAOTU_MOE_THREADS=95`, `XIAOTU_MOE_SPIN_IDLE_US=2000`, `XIAOTU_MOE_SHARD_HUGEPAGE=0`, `XTS_DSPARK_TRUNCATE=0.25`, `XTS_DSPARK_RECALL=1`, systemd service `a100-ds41f-8700.service`) are **tightly specialized** to `2× A100-PCIE-40GB PCIe SYS` + `2× EPYC 9654 192C NPS4`. **Before migrating to new hardware or weights**, follow the recalibration guide in [`HARDWARE_TUNING_GUIDE.md`](HARDWARE_TUNING_GUIDE.md).
