# `xiaotu-sglang` on Moore Threads M1000 (`lf-aibook`) Compatibility & Deployment Report

- **Branch**: `feature/m1000` (based on `master` `868b9cd`)
- **Target Host**: `lf-aibook` (`192.168.100.137` / `192.168.100.193`), deployed at `/home/lf/xiaotu-sglang`
- **Probe Evidence**: [`probe_m1000_results.json`](probe_m1000_results.json) (executed under [`env_m1000.sh`](env_m1000.sh)), build logs via [`build_m1000_so.sh`](build_m1000_so.sh)

---

## 1. M1000 SoC & Software Stack Facts (Measured)

| Item | Measured Value | Source |
|---|---|---|
| SoC / GPU | Moore Threads `M1000` (`AB100`), arch `mp_22` (`capability=[2, 2]`), `8` MPs | `torch.musa.get_device_properties(0)`, `mthreads-gmi` |
| CPU / OS | 12-core ARM `Cortex-A78` (`aarch64`), Ubuntu 24.04.5 LTS, kernel `7.0.14` | `lscpu`, `uname -a` |
| Memory Architecture | **30,781.81 MiB (30.06 GiB) Unified Memory** (`integrated=1`, no separate VRAM/RAM) | `musaDeviceGetAttribute`, `free -h`, `probe_m1000_compat.py` |
| Driver / SDK (isolated) | Driver `5.3.1-M1000` (`5.3.0-M1000` pkg), MUSA SDK `5.2.0` (`/opt/musa-sglang/usr/local/musa-5.2.0`), `mcc 5.2.0` | `/opt/musa-sglang/.../version.json`, `mthreads-gmi` |
| Python / Frameworks | Python `3.10.20`, `torch 2.11.0.post2`, `torch_musa 2.11.0.post2+395c00c`, `triton_musa 3.2.0+musa5.2.2`, `tilelang_musa 0.1.6.post2+musa.3`, `mate 0.2.5+20261101.torch2.11`, `sglang 0.5.18+20261101.torch2.11`, `sglang_kernel 0.4.6.post1+20261101.torch2.11`, `transformers 5.3.0` | `conda env: sglang-py310` |
| Disk Free | `/` 935G total, 226G free (before `Qwen4-35B-A3B-NVFP4` download) | `df -h /` |

> **Critical aarch64 Toolchain Note**: On Ubuntu 24.04 ARM64, `mcc` (`clang 14.0.0`) parses glibc's `<bits/math-vector.h>` during the device pass and fails on NEON/SVE SIMD declarations unless `-isystem /opt/musa-shim` is passed (documented in `/home/lf/sglang-m1000/env.sh` and wired into [`env_m1000.sh`](env_m1000.sh)).

---

## 2. Empirical Hardware & Runtime Verification

### 2.1 Unified Memory Architecture (`integrated=1`, `pageableMemoryAccess=0`)

1. **Device Attributes** (`musaDeviceGetAttribute` on device 0):
   - `integrated (18)` = **`1`**
   - `canMapHostMemory (19)` = **`1`**
   - `unifiedAddressing (41)` = **`1`**
   - `managedMemory (83)` = **`1`**
   - `concurrentManagedAccess (89)` = **`1`**
   - `pageableMemoryAccess (88)` = **`0`**
2. **Physical Pool Sharing Proven**:
   - Allocating & touching a `256 MiB` `torch.musa` tensor reduced host `/proc/meminfo` `MemAvailable` by **`258.86 MiB`** and `torch.musa.mem_get_info(0)` free memory by **`258.92 MiB`**.
   - Allocating & touching `256 MiB` via `musaHostAlloc(..., flags=2 /* musaHostAllocMapped */)` reduced `MemAvailable` by **`257.22 MiB`** and `torch.musa.mem_get_info(0)` free memory by **`257.66 MiB`**.
   - **Implication**: Host RAM and MUSA device memory share the exact same **30.06 GiB** physical pool (`31 GiB` swap exists on `/`). Traditional discrete-GPU offloading (`pin_memory()` / `CPU RAM offload` like S5000/A100 `ds41f`) frees **zero** memory on M1000 and risks OOM if total resident + pinned + KV exceeds ~27–28 GiB.
3. **Zero-Copy Coherence Proven**:
   - `musaHostAlloc(..., 2)` + `musaHostGetDevicePointer` (`host_ptr == dev_ptr` is **`True`**) + `torch._C._construct_storage_from_data_pointer`:
     - CPU writes Pattern A → GPU executes `t.mul_(2.0)` + `musa.synchronize()` → CPU reads exact `2*A` (`max_err=0.00e+00`).
     - CPU overwrites Pattern B → GPU executes `t.mul_(2.0)` + `musa.synchronize()` → CPU reads exact `2*B` (`max_err=0.00e+00`, `differ=True`), with **zero `memcpy`**.
4. **Pageable Pointer Caveat**:
   - Because `pageableMemoryAccess=0`, GPU Triton/MUSA kernels **cannot** directly dereference raw `mmap()` pageable host pointers (unlike NVIDIA GB10). `xiaotu-sglang`'s `qwen4_exp_ple_table.py` (`--ple-offload-backend=file` / `safetensors`) must take the host-staging path (`_stage_rows` or NVMe-backed staging into a `musaHostAllocMapped` zero-copy buffer) rather than direct kernel pointer dereferencing.

### 2.2 Compute Dtypes, Triton-MUSA & MUSA Graph

1. **Matmul Dtypes** (dual distinct-input verification):
   - `float16`: **PASS** (`err1=0.014824`, `err2=0.015598`, `differ=True`)
   - `bfloat16`: **PASS** (`err1=0.120945`, `err2=0.124985`, `differ=True`)
   - `float32`: **PASS** (`err1=0.0`, `err2=0.0`, `differ=True`)
   - `float8_e4m3fn`:
     - `torch._scaled_mm`: **UNSUPPORTED** (`RuntimeError: scaled_gemm is only supported for MUSA_ARCH >= 310`).
     - `torch_musa` / `muDNN(v3400)` `.to(torch.float8_e4m3fn)` on GPU: **BROKEN on `mp_22`** — emits `muDNN ERROR# NOT_SUPPORTED in Tensor::SetType` and writes corrupted bytes (`[0, 0, 0, 63]` for `[0.5, -1.0, 1.5, 2.0]` vs valid CPU E4M3 bytes `[48, 184, 60, 64]`).
     - **Workaround**: Keep FP8 storage as `uint8` / CPU `float8_e4m3fn.view(torch.uint8)` and decode in pure Triton/MUSA LUT/bitwise kernels (e.g., `probe/mp31_fp8_gemv.mu`'s `decode_e4m3fn`), avoiding `muDNN` `Tensor::SetType` completely.
2. **Triton-MUSA (`3.2.0+musa5.2.2`) on `mp_22`**:
   - Vector add: **PASS** (`err=0.00e+00`, `differ=True`).
   - `tl.dot` (`64x64 @ 64x64`): **PASS** for both `bfloat16` (`err=0.0`) and `float16` (`err=0.0`).
   - **Warp/Wavefront Sizing Alert**: `sglang` autotuner logs warn: `QY1/QY2 has 128 threads per warp, one should limit number of warps not exceed 8, so decrease self.num_warps: 16/32 to 8`. Any S5000 Triton configs with `num_warps > 8` will be clamped or must be tuned down for M1000.
3. **MUSA Graph Capture on `mp_22`**:
   - Zero-alloc `torch.musa.MUSAGraph` capture + replay (two distinct inputs): **PASS** (`err1=0.0`, `err2=0.0`, `differ=True`).
   - Allocation inside capture (`torch.empty(1024)` and `F.linear` inside `with torch.musa.graph(g):`): **ALLOWED** on `MUSA 5.3.0-M1000` + `torch_musa 2.11.0.post2` (unlike S5000 MUSA 5.2 where capture-time allocation fails). `libmusa_graph_arena.so` also compiles cleanly as a fallback.

---

## 3. `xiaotu-sglang` Component Compatibility Matrix on M1000 (`mp_22`)

### 3.1 `.mu` / `.c` Kernel Build & Runtime Results ([`build_m1000_so.sh`](build_m1000_so.sh))

11/11 attempted targets compiled cleanly for `--offload-arch=mp_22`:

| Source | Output `.so` | Build (`mp_22`) | Runtime Probe | Notes |
|---|---|---:|---:|---|
| `dev-docs/repro/ar_cpp/qfnmx_empty.mu` | `libqfnmx_empty.so` | **PASS** (70,960 B) | **PASS** (`rc=(0,0,0)`, `differ=True`) | Launch overhead probe |
| `dev-docs/repro/ar_cpp/qfnmx_gdn_conv.mu` | `libqfnmx_gdn_conv.so` | **PASS** (70,872 B) | Compiled | BF16 GDN causal conv1d |
| `dev-docs/repro/ar_cpp/qfnmx_hc.mu` | `libqfnmx_hc.so` | **PASS** (136,904 B) | Compiled | BF16 HyperConnection |
| `dev-docs/repro/ar_cpp/qfnmx_moe.mu` | `libqfnmx_moe.so` | **PASS** (71,200 B) | Compiled | Early MXFP4 MoE prototype |
| `dev-docs/repro/ar_cpp/qfnmx_qsa2.mu` | `libqfnmx_qsa2.so` | **PASS** (70,928 B) | Compiled | BF16 sparse attention |
| `probe/mp31_bf16_gemv.mu` | `libmp31_bf16_gemv.so` | **PASS** (204,216 B) | **PASS** (`rc=(0,0)`, `max_err=(0.0295, 0.0453)`) | BF16 small-M GEMV |
| `probe/mp31_hc_fused.mu` | `libmp31_hc_fused.so` | **PASS** (137,504 B) | Compiled | Fused HyperConnection |
| `probe/mp31_mxfp4_moe_v4.mu` | `libmp31_mxfp4_moe_v4.so` | **PASS** (71,040 B) | **PASS** (`cos=0.999999`, `rel_err=0.00329`) | E2M1 LUT + E8M0 MoE |
| `tools/csrc/mp31_mxfp4_moe.mu` | `_mp31_mxfp4_moe.so` | **PASS** (71,000 B) | Compiled | Hot-pool MXFP4 MoE |
| `probe/mp31_fp8_gemv.mu` | `libmp31_fp8_gemv.so` | **PASS** (137,064 B) | Compiled | Pure FP32 LUT E4M3FN decode (no hw FP8) |
| `patches/musa_graph_alloc/arena_alloc.c` | `libmusa_graph_arena.so` | **PASS** (70,424 B) | Compiled | Host C allocator shim |
| `tools/csrc/mp31_fp8_block_gemm.mu` | — | **SKIP** | Unsupported | S5000 `mp_31` MUTLASS TME / FP8 tensor core |
| `probe/qfnmx_lsa_ar.mu` | — | **SKIP** | Unsupported | Multi-GPU MCCL 2.4.0 LSA (M1000 is 1× GPU, `libmccl 2.11.4`) |

### 3.2 Python Layer & Upstream Stack Gaps

| Component | Status on M1000 | Gap / Action Needed on `feature/m1000` |
|---|---|---|
| Vendor `sglang 0.5.18+20261101` (`/home/lf/sglang-m1000`) | Installed & untouched | Does **not** include `Qwen4Moe` (`has_qwen4_in_vendor_sglang=False`). |
| `mate 0.2.5+20261101` | Installed | Exports `gdn_prefill`, `gdn_decode`, `hyperconnection`, `mhc_pre`, `mega_moe`, `chunk_gated_delta_rule`. |
| `xiaotu-sglang/src/python` | Incremental overlay (~185 `.py` files) | Built on `sglang-musa` `0becf8ba8` (`qwen4_exp.py` + `ds41f`), contains hardcoded `/home/mccuseradmin/s5000/transfer/lib*.so` paths in `qwen4_exp.py`, `qwen2_moe.py`, `hyperconnection.py`, `qwen_sparse_attn_backend.py` (fixed via `QFNMX_SO_DIR` in `patches/qfn_tp2_mtp_adaptive_2026-12-03.patch` or `m1000` overlay). |
| `a100/` | CUDA SM80-only | Not applicable to MUSA. |
| `xiaotu-moe` (`ds41f` CPU MoE) | x86_64 AVX-512 only | Incompatible with ARM64 `aarch64` (and unnecessary once experts use M1000 unified memory + NVMe slot paging). |

---

## 4. `RadixArk/Qwen4-35B-A3B-NVFP4` Feasibility & Porting Plan

Inspected from `/home/lf/models/Qwen4-35B-A3B-NVFP4/{config.json,hf_quant_config.json,model.safetensors.index.json}` and completed shards `00001..00003`:

1. **Model & Quantization Profile**:
   - **Architecture**: `Qwen4MoeForConditionalGeneration` (`model_type="qwen4_moe"`, `text_config.model_type="qwen4_moe_text"`), 40 layers (3:1 `linear_attention` GDN + `full_attention`), `hidden_size=2048`, `num_experts=256`, `num_experts_per_tok=8`, `moe_intermediate_size=512`, `shared_expert_intermediate_size=512`, `hc_count=4`, `hc_lowrank=256`, `ple_layer_ids=[2]`, `mtp` 1-layer hybrid.
   - **Total Checkpoint Size**: **`43.643 GiB`** (`46,861,194,748` B in index; `124,267` tensors across 11 shards).
   - **Quantization (`hf_quant_config.json`)**: `modelopt 0.48.0` `MIXED_PRECISION`:
     - **40 layers of routed `mlp.experts`**: **`NVFP4` (`group_size=16`)** (`122,882` tensors).
     - **1× PLE `ngram_embedding`**: **`FP8`** (`128` shards × `[1250028, 128]` `F8_E4M3` = **`19.07 GiB`**).
     - **All dense linear layers, GDN, attention, shared experts, `embed_tokens`, `lm_head`, `visual`, `mtp`**: **`bfloat16`** (unquantized — **does NOT require M1000 hardware FP8 GEMM**!).
2. **Why It Cannot Naively Fit Resident on M1000**:
   - `43.64 GiB` weights > `30.06 GiB` total unified memory (~27 GiB usable after desktop + OS).
   - Even stripping `visual` + `mtp`, `19.07 GiB` PLE + `~22+ GiB` routed experts + dense layers still exceeds 30 GiB.
3. **Recommended Porting Path on `feature/m1000`**:
   1. **Register `qwen4_moe` / `qwen4_moe_text` / `Qwen4MoeForConditionalGeneration`** as aliases/adapters on top of `qwen4_exp.py` & `configs/qwen4_exp.py`, cleanly integrated as an overlay on vendor `sglang 0.5.18+20261101` (preserving vendor `sglang-m1000`).
   2. **PLE Offload via NVMe + Unified-Memory Mapped Staging (`19.07 GiB` saved)**: Use `qwen4_exp_ple_table.py`'s `safetensors`/`file` mmap + host-staging path (`pageableMemoryAccess=0`), reading `F8_E4M3` as `uint8` into a small `musaHostAllocMapped` zero-copy buffer and dequantizing via Triton/MUSA LUT (bypassing broken `muDNN` FP8 cast).
   3. **NVFP4 (`group_size=16`) MoE `.mu` Kernel (`mp_22`)**: Adapt [`probe/mp31_mxfp4_moe_v4.mu`](../probe/mp31_mxfp4_moe_v4.mu) (which already builds and passes with `cos=0.999999` on `mp_22`) from MXFP4 (`group_size=32`, E8M0) to **NVFP4** (`group_size=16`, FP8 E4M3 local `weight_scale` decoded via 256-entry LUT + FP32 `weight_scale_2` tensor scale) — no FlashInfer / CUTLASS SM100+ needed!
   4. **Bounded Expert Slots + Unified-Memory Zero-Copy Banks (`~22 GiB` saved)**: Combine the NVFP4 MoE kernel with NVMe-backed bounded expert slots (following `/home/lf/sglang-m1000/qwenai/overlay/{mapped_banks.py,aibook_slots.py}`) so only active/hot expert slots reside in the 30 GiB unified memory pool.
