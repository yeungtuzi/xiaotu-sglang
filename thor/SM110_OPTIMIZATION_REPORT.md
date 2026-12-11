# Jetson AGX Thor (`sm_110`) Bottleneck Diagnosis & `feat/sm110` Optimization Report

Target model & runtime: `Qwen4-35B-A3B-NVFP4` served via SGLang (`xiaotu-sglang-thor:sm110`, CUDA SM110, 20 SMs, 32 MB L2, 122 GiB unified LPDDR5X, `NV Power Mode: MAXN`, CPU `performance` governor) on port `8700` with SSD PLE mmap offload (`SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB=2`), `2x256K` (`524,288`) KV cache, `max_running_requests=2`, and `NEXTN` MTP (`3` steps, `4` draft tokens).

---

## 1. Bottleneck Diagnosis on Jetson AGX Thor (`sm_110`)

Measured sustained LPDDR5X device copy bandwidth (`copy_` 512 MB at `MAXN`): **`256.4 GB/s`** (94% of the 273 GB/s theoretical peak).

### Why Decode (`bs=1..2`) is Overwhelmingly Bandwidth-Bound (~80%+)

Even though routed MoE experts are already NVFP4 (`18.12 GB` across 256 experts, `top_k=8` -> only **`0.566 GB/tok`** active), almost every other layer in `Qwen4-35B-A3B-NVFP4` is stored and executed in **BF16**:

| Component | Format | Checkpoint Size | Active Bytes / Step | Share of `bs=1` Traffic |
| :--- | :--- | ---: | ---: | ---: |
| `linear_attn` (30 GDN layers: `in_proj_qkvz`, `out_proj`, etc.) | BF16 | 2.023 GB | 2.023 GB | 38.0% |
| `lm_head` (`[248320, 2048]`) | BF16 | 1.017 GB | 1.017 GB | 19.1% |
| `hyper_connection` (40 layers) | BF16 | 0.686 GB | 0.686 GB | 12.9% |
| `self_attn` (10 QSA layers) | BF16 | 0.571 GB | 0.571 GB | 10.7% |
| `shared_expert` (40 layers) | BF16 | 0.252 GB | 0.252 GB | 4.7% |
| Other dense (`other_lm`, `ple_other`) | BF16 | 0.084 GB | 0.084 GB | 1.6% |
| `routed_experts` (`8/256` active) | NVFP4 | 18.119 GB | **0.566 GB** | **10.6%** |
| GDN recurrent state R+W (`FP32`) | FP32 | — | 0.120 GB | 2.3% |
| **Total Target Step (`bs=1`)** | — | — | **5.32 GB** | **100%** |

- **Roofline without MTP**: `256.4 GB/s / 5.32 GB = 48.2 tok/s` vs `39.88 tok/s` measured GPU-resident (82.7% of DRAM roofline). **87% of active traffic came from BF16 dense weights**.
- **Why MTP (`NEXTN`, `steps=3`) only gained ~10–18% before `feat/sm110`**: During each 3-step draft rollout, BF16 `lm_head` (`1.017 GB`) was streamed **3 times (`3.05 GB`, ~12.4 ms)** on top of target verify (`~6.4 GB`), plus 1 layer of BF16 MTP weights.
- **Secondary Bottleneck (~15–20%, spikes on cold misses): Latency**:
  1. SSD PLE 3-gram random GPU ATS page faults under the 2 GiB RSS cap (can drop individual decode windows to `~16–19 tok/s` until working set warms).
  2. Triton FP32 GDN MTP verify (`58.1 µs` `B=1` / `109.3 µs` `B=2` per layer × 30 layers) and SM120-gated optimizations that were skipped on `sm_110`.

---

## 2. Comparison with `NVIDIA/hyperflare-inference`

Examining `NVIDIA/hyperflare-inference` and `local-inference-lab/hyperflare-recipes` (`qwen38`):
- **Non-transferable / SM120-121 specific**: `b12x` MoE kernels (`B12xNvfp4Runner`, `B12xW4A16Runner`) and `fp8_blockwise_scaled_mm` / `sm120_fp8_e3m4` target SM103/SM120/SM121; `fp8_blockwise_scaled_mm` fails explicitly on `sm_110`. Meanwhile `sm120_fp6_e2m3_gemv` SIMT runs poorly on Thor's 20 SMs (`4,098 µs` at `M=4`, `5,877 µs` at `M=8` for `lm_head`).
- **Secondary on Thor**: Helios Rust zero-Python host loop reduces CPU launch latency, which is small relative to `5–10 GB/step` DRAM streaming latency inside already-captured CUDA graphs.
- **High-leverage transferable ideas implemented in `feat/sm110`**:
  1. **Quantizing BF16 dense projections, shared experts, and `lm_head`** using kernels that actually saturate LPDDR5X on Thor `sm_110` (`torch._scaled_mm` rowwise FP8 W8A8 for dense + target `lm_head`; Marlin NVFP4 W4A16 for the draft-only `lm_head`).
  2. **MXFP8 HyperConnection mix** (`--enable-fp8-hc-mix`, Triton `fused_hc_mix_fp8` runs natively on `sm_110` 20 SMs).
  3. **BF16 GDN state + FlashInfer GDN kernels** (`--mamba-ssm-dtype bfloat16 --linear-attn-decode-backend flashinfer`), cutting GDN state bandwidth in half and replacing Triton FP32 verify with FlashInfer BF16 CuTe DSL.

---

## 3. DRAM-Cold Kernel Shootout on Thor `sm_110` (`64 MB` L2 flushed/iter)

| Layer Shape (`N × K`) | BF16 | Rowwise FP8 W8A8 (`torch._scaled_mm`) | Marlin NVFP4 W4A16 | Note |
| :--- | ---: | ---: | ---: | :--- |
| `lm_head` `[248320, 2048]` (`M=1..8`) | `4,135–4,274 µs` | **`1,984–2,120 µs` (`2.02×`)** | **`1,234–1,240 µs` (`3.36×`)** | FP6 SIMT was `2,879–5,877 µs` (rejected) |
| `gdn_qkvz` `[12288, 2048]` (`M=1..8`) | `274.2 µs` | **`176.3–177.9 µs` (`1.55×`)** | `110.8–113.2 µs` (`2.46×`) | Rowwise FP8 also wins `M=512`: `315 -> 197 µs` (`1.60×`) vs Marlin `673 µs` |
| `qsa_qkv` `[9216, 2048]` (`M=1..8`) | `238.0 µs` | **`149.2–152.6 µs` (`1.58×`)** | `86.5–87.8 µs` (`2.73×`) | Rowwise FP8 `M=512`: `251 -> 164 µs` (`1.53×`) |
| `out_proj / o_proj` `[2048, 4096]` (`M=1..8`) | `136.9 µs` | **`74.5 µs` (`1.84×`)** | `43.9–45.9 µs` (`3.05×`) | Rowwise FP8 `M=512`: `165 -> 124 µs` (`1.33×`) |
| `sh_up` `[1024, 2048]` (`M=1..8`) | `44.2 µs` | **`28.0–28.5 µs` (`1.56×`)** | `14.1–16.1 µs` (`2.79×`) | Rowwise FP8 `M=512`: `75.6 -> 59.1 µs` (`1.28×`) |
| `sh_down` `[2048, 512]` (`M=1..8`) | `26.4 µs` | **`18.2–19.2 µs` (`1.45×`)** | `10.8–12.0 µs` (`2.20×`) | Rowwise FP8 `M=512`: `48.7 -> 33.5 µs` (`1.45×`) |
| `hc_mix` `[8192, 256]` (`M=1..8`) | `74.5–75.8 µs` | **MXFP8 `61.2–63.0 µs` (`1.22×`)** | — | `rel_err = 0.0024–0.0028` |
| `gdn_verify` (`B=1, T=4` / `B=2, T=4`) | Tri FP32 `58.1 / 109.3 µs` | Tri BF16 `38.7 / 71.5 µs` | **FI BF16 `34.6 / 58.1 µs` (`1.68× / 1.88×`)** | Parity vs Triton BF16: `out rel_err = 0.00003` |

*Key insight*: **Rowwise FP8 W8A8 (`torch._scaled_mm`) wins on BOTH decode (`M=1..8`) AND prefill (`M=512`)**, whereas Marlin W4A16 regresses prefill (`0.42–0.69×`) — making NVFP4 ideal for the **draft-only `lm_head`** (decode-only `M=1..2`, `3.36×` speedup, zero target logit change) and Rowwise FP8 ideal for **target/MTP dense layers + target `lm_head`**.

---

## 4. Implementation in `feat/sm110`

- [`thor/sm110_fp8_dense.py`](./sm110_fp8_dense.py): `Sm110Fp8RowwiseLinearMethod(QuantizeMethodBase)`, chunked per-channel FP8 quantizer, decoder/linear-attn filter (`linear_attn.{in_proj_qkvz, out_proj}`, decoder `layers.*.{qkv_proj, o_proj}`, `shared_expert.{gate_up_proj, down_proj}`, target `lm_head`; preserves `in_proj_ba`, `indexer`, routers, `visual`, embeddings in BF16).
- [`thor/patch_thor_sm110.py`](./patch_thor_sm110.py): Unified idempotent patcher (`--check` / `--apply`: 41 `Qwen4Moe`/Thor compat edits + 14 SM110 perf edits):
  - `nvfp4_draft_head.py`: Enable `is_sm110_supported()` and support `weight_channel_scale` rowwise FP8 source heads.
  - `fp8_lm_head.py` & `fp8_shared_expert.py`: Delegate `quantize_lm_head_to_fp8_block128` / `quantize_linear_to_fp8_block128` to `sm110_fp8_dense` when `is_sm110_supported()`.
  - `qwen4_exp.py` & `qwen4_exp_mtp.py`: Opt-in `SGLANG_SM110_FP8_DENSE=1` load-time hook (before `finalize_fused_in_proj()`).
  - `gdn_flashinfer.py` & `attention_hook.py`: Allow `sm_major == 11` (`supports_target_verify`, `is_sm110` default FlashInfer GDN with BF16 state, plus `int32` coercion on `cache_indices` to prevent CuTe DSL `Int64/Int32` join errors).
- [`thor/test_sm110_units.py`](./test_sm110_units.py): GPU unit & CUDA-graph test suite (all 4 suites pass on Thor `sm_110`).
- [`thor/run_qwen4.sh`](./run_qwen4.sh): Production port `8700` launch script (`--restart unless-stopped`, SSD PLE 2 GiB cap, 524K KV cache, concurrency 2, MTP NEXTN + full SM110 optimization stack).

---

## 5. End-to-End Before/After Results (Live Port `8700`, MTP `NEXTN` Enabled)

Captured via [`thor/bench_sm110_e2e.py`](./bench_sm110_e2e.py) (`base_v1` = baseline on same hardware & service constraints; `sm110_v1` = first pass post-boot with 4-req queue check; `sm110_v2` = warm pass):

| Metric | Baseline (`base_v1`) | `feat/sm110` (`v1` / `v2` warm) | Delta (Warm `v2` vs `base_v1`) |
| :--- | ---: | ---: | ---: |
| `bs=1` Code Decode (`tok/s`) | `48.69` | `82.88` / **`75.10`** | **`+54.2%`** (`+70.2%` on `v1`) |
| `bs=1` Chinese Decode (`tok/s`) | `44.16` | `68.13` / **`71.10`** | **`+61.0%`** |
| `bs=1` Math Decode (`tok/s`) | `27.65` *(cold PLE miss)* | `96.96` / **`99.96`** | **Peak `104.86 tok/s` logged** |
| `bs=2` Concurrent Agg Decode (`tok/s`) | `61.48` (`8.59 s`) | `92.22` / **`98.17`** (`5.34 s`) | **`+59.7%`** (Peak **`117.7–119.0 tok/s`**) |
| `bs=2` Concurrent Total Out (`tok/s`) | `59.60` | `89.48` / **`95.91`** | **`+60.9%`** |
| Prefill ~3,053–3,056 tokens (`tok/s` / TTFT) | `3732.7` (`0.818 s`) | `3575.9` (`0.855 s`) / **`3704.2`** (`0.825 s`) | Neutral (~`-0.8%`) |
| MTP `accept len` range | `2.12–3.05` | `2.07–3.12` | Preserved |
| 4-req Queue Test (`#running-req <= 2`) | Passed (`max=2`) | Passed (`4/4` OK in `3.33 s`, `#queue=2`) | Preserved |
| OS Memory (`free -h`: `used / avail`) | `54 GiB / 67 GiB` | `53 GiB / 69 GiB` (`70 GiB` idle) | **`+2–3 GiB` extra free RAM** |

### Quality & Service Verification
- **Math reasoning**: Exact answer (`16 full boxes, with 3 widgets left over.`).
- **Long-context needle (`3,046` prompt tokens)**: Exact recall (`273 GB/s bandwidth, 20 SMs, and a 32 MB L2 cache`).
- **Chinese & Python LRU/RLock code**: Coherent, well-structured, zero repetition/NaN.
- **Container status**: `xiaotu-sglang-qwen4` running on `0.0.0.0:8700` with `--restart unless-stopped`; `immich_remote_ml_ort126_gpu_lab` and `chatgpt2api` undisturbed and healthy.
