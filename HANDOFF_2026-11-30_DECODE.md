# Decode Optimization Handoff — DeepSeek-V4.1-Flash (`ds41f`) on MTT S5000

**Date / Time**: `2026-11-30 10:35 CST`  
**Repo / Branch**: `/root/lvllm/repos/xiaotu-sglang` (`exp/causal-dump`, remote `origin = https://github.com/yeungtuzi/xiaotu-sglang.git`)  
**Codebase in Container**: `ssh musa` -> container `sgl52run` -> `/h/sglang-qsa/python/sglang/srt/layers/moe/`

---

## 1. Goal Progress Indicator

| Phase | Target Metric | Current Best Verified | Live Server (`dec12`) | Progress vs Target |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: Cold Prefill** (`--disable-radix-cache`) | `1,200 – 1,500 tok/s` | **`1,682.0 tok/s`** (`prefill-final-1682tps`) | N/A (Phase 1 locked) | **112% — ACHIEVED & LOCKED** |
| **Phase 2: Decode `bs=1`** | `>= 50 tok/s` (`<= 20.0 ms/step`) | **`56.5 ms/step`** (`dec10`: `17.7 tok/s` step rate, `15.16 tok/s` `Decode batch`, `[BS1] wall=2.945s`) | `71.2–77.9 ms/step` (`[BS1] wall=2.962s`, `10.80 eff_tps`) | **35.4%** (`dec10`, `~2.8x` needed) |
| **Phase 2: Decode `bs=4`** | `>= 150 tok/s` (`<= 26.67 ms/step`) | **`46.26 tok/s`** `Decode batch` (`dec10`: `81.0 ms/step`) | `40.74 tok/s` `Decode batch` (`91.5–105.5 ms/step`, `[BS4] wall=4.239s`, `30.20 agg_tps`) | **30.8%** (`dec10`, `~3.24x` needed) |
| **Constraint: KV-Cache** | `4 × 512K` context preserved | **`full_token = 3,153,664`** (`--mem-fraction-static 0.28`) | **`full_token = 3,153,664`**, **`avail_mem = 44.31 GB`** | **100% INTACT** |

---

## 2. Live Environment & How to Operate Safely

### Hardware & Container Access
- **Host**: `ssh musa` — Dual AMD EPYC 9T34 (`128` cores total, **`NPS=1` / `NUMA=2`**). Do **NOT** pass `taskset -c 0-63`; keep `XIAOTU_MOE_THREADS=128` to span both sockets' memory bandwidth.
- **GPUs (`mthreads-gmi`)**:
  - **`GPU0`**: Reserved — **NEVER TOUCH GPU0**. Verified `0 MiB` throughout.
  - **`GPU1`**: Dedicated SGLang inference server (`MUSA_VISIBLE_DEVICES=1`, port `31010`). Currently `35,744 / 81,920 MiB` (`avail_mem = 44.31 GB` free after capture).
  - **`GPU2`**: Dedicated offline Triton / MUSA kernel microbench (`MUSA_VISIBLE_DEVICES=2`), currently `0 MiB`.
- **Container**: `sgl52run` (`/opt/py52`, `/opt/musa52`, `python3.10`). Always load env before Python scripts:
  ```bash
  export MUSA_HOME=/opt/musa52/musa
  export PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin
  export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
  export PYTHONPATH=/opt/py52:/h/sglang-qsa/python
  ```

### Current Live Service (`dec12`)
- **PIDs in `sgl52run`**:
  - Launcher: `16195` (`/h/probe/run_dec12.sh`)
  - Scheduler: `17001` (`sglang::scheduler`)
  - Detokenizer: `17002` (`sglang::detokenizer`)
  - *(Note: earlier killed servers left `<defunct>` zombies `4191/4192/10521/10522` holding 0 GPU memory.)*
- **Log & Config**:
  - Log: `/h/probe/ds41f_dec12.log`
  - Hot env file: `/h/probe/xts_env` (`HOT_EXPERTS_PER_LAYER=0`, `HOT_EXPERTS_ACTIVE=0`, `OVERLAP_SHARED_EXPERTS=1`, `FAST_BLK32=1`, `FAST_BLK32_CACHE_BF16=1`, `MUSA_MHC=1`, `FAST_DECODE_INDEXER=1`, `FAST_Q_NORM_ROPE=1`, `FAST_VISION_TOPK=1`, `DECODE_LAYER_SYNC=0`, `DECODE_TIMING=1`)
  - Engine gate: `/h/probe/arm_engine` (already exists/armed).
- **Important Note on Restoring `dec10` Best Baseline (`46.26 tok/s`)**:
  - `dec12` ran with `OVERLAP_SHARED_EXPERTS=1` captured into `BreakableCUDAGraph` Segment 0, which turned out slower on step wall time (`40.74` vs `46.26 tok/s`; root cause in Section 4).
  - To restore the `dec10` (`46.26 tok/s` `bs=4`, `56.5 ms/step` `bs=1`) configuration without changing any code, simply set `OVERLAP_SHARED_EXPERTS=0` in `/h/probe/xts_env` **before launching a fresh server**. (Changing `/h/probe/xts_env` alone does not rewrite already-captured CUDA graph segments in `dec12`.)

### Non-Negotiable Operational Rules (`IRON_RULES`)
1. **Never touch `GPU0`**. Offline tests use `MUSA_VISIBLE_DEVICES=2`; server uses `MUSA_VISIBLE_DEVICES=1`.
2. **Always set `ulimit -c 0`** before launching server or tests (multi-hundred-GB core dumps from 200+ GB pinned RAM + Engram mmap).
3. **Never use `pkill -f` or `pgrep -f`**. Query `ps -ef` and `kill -9 <exact_pids>` only.
4. **Wait for GPU1 memory release after `kill -9`**: `sglang::scheduler` holds 128 C++ threads + Engram hugepages + MUSA context and takes **~18–20 seconds** after `kill -9` before `mthreads-gmi` drops `GPU1` to `0 MiB`. Always poll `mthreads-gmi` until `GPU1 == 0 MiB` before relaunching!
5. **`/h/probe/arm_engine` ordering**: Always `rm -f /h/probe/arm_engine` BEFORE starting the server, and only `touch /h/probe/arm_engine` **AFTER** `/health` returns `200` and decode CUDA graph capture finishes. Once armed, the first request triggers a one-time lazy C++ `xiaotu_moe` engine build across all 40 layers (observed `[WARM+ACC] dt=199.57s` in `dec12`).
6. **Runtime flags**: Never introduce new `QFNMX_*` flags — use `XTS_*` read dynamically via `/h/probe/xts_env` (`qfnmx_cpu_moe._env()`).
7. **Syncing code**: Edit locally in `/root/lvllm/repos/xiaotu-sglang/tools/`, `py_compile`, and copy via `ssh musa "docker exec -i sgl52run tee /h/sglang-qsa/python/sglang/srt/layers/moe/<file> > /dev/null" < tools/<file>`.

---

## 3. Decode Optimization Progression (Verified Observations)

| Run | Tag / Commit | Key Changes | Accuracy (`/h/probe/warm_acc.py`) | `bs=1` Steady `[eng-t]` / `step` | `bs=4` `Decode batch` / `step` | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`dec09`** | `decode-wave5-fused-qnr-vtopk-idx` (`9e0df96`) | BF16 weight cache, Split-K MLA, `@eager_on_graph`, BK=4096 `mhc` rsqrt | Pass (`' Paris. The population...'`) | `pre=1.32` (`+19.2 ms/step` GPU vs `dec10`) | `38.80 tok/s` (`93.4–103 ms/step`) | Old `FAST_DECODE_INDEXER` never triggered during graph replay because capture `lmax` used buffer shape |
| **`dec10`** | **`decode-wave6-mhc-vtopk-idx-out`** (`d8b5e87`) | **Best verified baseline**: Fused `SplitK=40`+Sinkhorn mHC, graph-safe dynamic `FAST_DECODE_INDEXER` (`@eager_on_graph` + `init_forward_metadata_out_graph`), `D=576` `Q-Norm+RoPE`, 5-arg `vision_topk`, direct `out.copy_` in `_engine_decode` | **Pass** (`' Paris. The population is 2.1 million...'`, coherent `bench_dec_clean.py`) | **`56.5 ms/step`** (`17.7 tok/s` step, `pre=0.84 call=0.35 rest=7.3`; `15.16 tok/s` `Decode batch`; `[BS1] wall=2.945s`) | **`46.26 tok/s`** (`81.0 ms/step`, `pre=0.96 call=0.77 rest=8.2`) | Indexer layers `L24/28/32/36` dropped `1.83 -> 0.73 ms`; `L20` `3.31 -> 1.14 ms`; `L2/L8` `2.38 -> 1.33 ms`; `L14` `2.75 -> 1.70 ms`; normal layers `0.73–0.75 ms` |
| **`dec11`** | `decode-wave7-fp8-hotpool` (`320b591`) | Tested FP8+E8M0 `HotExpertPool` `S=16/384` (`21.8 GiB` VRAM, `max_gpu=3:10`, async `hot_stream`) | **Regressed** (looping `' a city in the world...'`) | `12.43 tok/s` | `41.47 tok/s` | Two causes found: (1) consecutive `_load_slot` overwrote shared `stage_*_cpu` pinned buffers before async DMA finished; (2) `20.9%` hit rate (`11380/54480`) left ~18–19 experts on CPU (`~0.75 ms`) while Python/stream overhead added `+0.25 ms/layer` |
| **`dec12`** | `decode-wave8-overlap-shared` (`fe3e70d`) | Fixed `_load_slot` DMA race (`stream.synchronize()`); tested `OVERLAP_SHARED_EXPERTS=1` (`HOT_EXPERTS=0`) | **Pass** (`' Paris. The population is 2.1 million. The Eiffel Tower is 324 meters tall. The Louvre'`, `dt=1.907s`; `COH: ' IF, ID, EX, MEM, WB. IF stage'`) | `71.2–77.9 ms/step` (`pre=0.72–0.77 call=0.75–0.88 rest=8.0–9.1`; `[BS1] wall=2.962s eff_tps=10.80`) | `40.74 tok/s` (`91.5–105.5 ms/step`, `pre=0.81–0.86 call=1.20–1.46 rest=7.1–9.8`; `[BS4] wall=4.239s agg_tps=30.20`) | **`pre` dropped `-0.10 to -0.13 ms/layer`** (`[lsync]` normal layers `0.61–0.63 ms`), proving GPU overlap worked — **but** eager Python launch of `shared_experts` added `+0.47–0.52 ms/layer` (`+20 ms/step`) to `call=` before `eng.cpu_prefill` started |

### `dec12` Exact `[lsync]` Per-Layer Snapshot (`DECODE_LAYER_SYNC=1`, `2026-11-30 10:34`)
Representative clean step (`bs=1` / `1-req lsync`):
```text
L0=0.78 L1=0.97 L2=1.20 L3..L7=0.62-0.63 L8=1.19 L9..L13=0.61-0.63 L14=1.56 L15..L19=0.61-0.63 L20=1.01 L21..L39=0.61-0.65
```
*(Notice: non-indexer layers fell from `0.73–0.75 ms` (`dec10`) to `0.61–0.64 ms` (`dec12`), isolating GPU `shared_experts` cost inside `BreakableCUDAGraph` at `~0.12 ms/layer = ~4.8 ms/step`.)*

---

## 4. Key Architecture Findings & Dead Ends (Do Not Repeat)

1. **Eager Python `OVERLAP_SHARED_EXPERTS=1` (`dec12`)**:
   - **Finding**: Moving `shared_experts` out of `BreakableCUDAGraph` Segment 0 into Python `@eager_on_graph` reduces GPU sync time by `~4.8 ms/step` (`-0.12 ms/layer`), **but** adds `~19–21 ms/step` (`+0.47–0.52 ms/layer`) of eager PyTorch/MUSA Python dispatch latency **serially before** `eng.cpu_prefill` blocks.
   - **Takeaway**: Only attempt `shared_experts` overlap if `shared_experts` stays **inside the captured CUDA graph** (using `alt_stream` fork inside Segment 0 / fused single kernel before the `@eager_on_graph` CPU break? Wait: `@eager_on_graph` breaks segments, so an `alt_stream` launch right before segment end won't overlap cleanly unless launched inside the break as a **single C/C++ MUSA launch** with `<15 us` host overhead!). Keep `OVERLAP_SHARED_EXPERTS=0` for normal serving until/unless `shared_experts` host launch overhead is <20 us.
2. **Small `HotExpertPool` (`S=16/384` in `dec11`) on 128-core CPU `xiaotu_moe`**:
   - **Finding**: At `bs=4` (`4 tokens × 6 experts = 24 pairs`), `S=16/384` only hits `20.9%` of assignments, leaving ~18–19 experts to run on CPU. CPU `xiaotu_moe` latency is nearly flat between `18` vs `24` routed experts (`~0.75 ms`), while Python `tolist()` + stream/event synchronization adds `+0.25 ms/layer` (`call=0.77 -> 1.01 ms`).
   - **Dead end**: Partial BF16 `torch.bmm + index_select` hot pool was `1,520 us` for `U=2` (weight copy overhead). Only zero-copy FP8 coalesced kernel (`_fp8_blk32_gu_v2_kernel`: `76–421 us` for `P=1..12`) is fast enough, and it only saves CPU time if either (a) **all** experts for some tokens hit or (b) hit rate reaches `>=50–70%` (`S >= 64+`) using VRAM freed from FP8 dense GEMVs + C++ dispatch inside `xiaotu_moe` (eliminating Python `tolist()` overhead).
3. **`Split-K=40` mHC (`dec10`) + Indexer Fix (`dec10`) ARE Major Wins**:
   - `make_forward_metadata_from_raw_decode` passed `max_seq_len = req_to_token.shape[1]` (buffer capacity > 512), preventing old `FAST_DECODE_INDEXER` from running in `dec09`. Graph-safe dynamic tracking via `init_forward_metadata_out_graph` + `_short_decode_slots_kernel` completely eliminated indexer overhead on `L24/28/32/36` (`1.83 -> 0.73 ms`) and slashed `L2/L8/L14/L20`.
4. **HotPool DMA Staging Race Fix (`fe3e70d`)**:
   - `LayerHotPool._load_slot` in `tools/hot_expert_pool.py` now synchronizes `st["stream"]` before overwriting shared pinned `stage_*_cpu` buffers across consecutive fills/swaps. Verified fix in code & `py_compile`; live re-enable requires `HOT_EXPERTS_PER_LAYER > 0` (`S >= 48–64`) + faster dispatch.

---

## 5. Git Commit & Tag Inventory (`/root/lvllm/repos/xiaotu-sglang`)

- `fe3e70d` (`decode-wave8-overlap-shared`): Fix `hot_pool` DMA staging sync race + add `OVERLAP_SHARED_EXPERTS=1` (`tools/hot_expert_pool.py`, `tools/qfnmx_cpu_moe.py`, `tools/musa_prefill_opt.py`)
- `320b591` (`decode-wave7-fp8-hotpool`): FP8+E8M0 `HotExpertPool` + async `hot_stream` + `max_gpu_pairs`
- `d8b5e87` (`decode-wave6-mhc-vtopk-idx-out`): **Best Decode Baseline (`dec10`)** — `SplitK=40`+Sinkhorn mHC, graph-safe dynamic `FAST_DECODE_INDEXER`, `D=576` `Q-Norm+RoPE`, 5-arg `vision_topk`, direct `out` copy
- `prefill-final-1682tps`: Locked Phase 1 Cold Prefill (`1,682.0 tok/s`)

---

## 6. Prioritized Next-Session Roadmap (Closing the Remaining `~3x` Gap)

Current `dec10` floor is **`~56.5 ms/step` (`bs=1`: `~33.6 ms GPU + 14.0 ms CPU + 8.9 ms Python/graph`)** and **`~81.0 ms/step` (`bs=4`: `~38.4 ms GPU + 30.8 ms CPU + 11.8 ms rest`)**. Target requires `<= 20.0 ms/step` (`bs=1`) and `<= 26.67 ms/step` (`bs=4`). Single-kernel tweaks alone cannot deliver `3x`; execute in priority order:

1. **P0 — Built-in 3-Layer MTP / `SpeculativeAlgorithm.DSPARK` (Biggest Lever: `~2–3x` Token Multiplication)**
   - Model config already has `num_nextn_predict_layers: 3` and `dspark_target_layer_ids: [37, 38, 39]`.
   - SGLang-QSA has full infrastructure in `/h/sglang-qsa/python/sglang/srt/speculative/dspark_components/`.
   - Verifying 4 tokens (`1 + 3` draft) in one decode step uses the `bs=4` step time (`~81 ms/step` -> with `~2.5–3.0` accepted tokens per step = **`31–37 tok/s` single-stream `bs=1`**, pushing close to `50 tok/s` once combined with P1 below!).
   - Verify MUSA compatibility of draft/target speculative wiring and `QFNMX_CPU_EXPERTS=1` (verifying `T=4` drafts reuses the already-fast `xiaotu_moe` CPU batch path!).

2. **P1 — True FP8 Block-32 Decode Dense GEMV (`q_b`, `o_proj`, `q_a`, `kv_a` & `shared_experts`)**
   - Currently `FAST_BLK32_CACHE_BF16=1` caches BF16 dense weights and runs `F.linear` (`1595 GB/s`).
   - At `bs=1..4` decode, dense GEMVs are HBM-bandwidth bound: FP8 (`1 byte/elem`) halves dense HBM bytes transferred vs BF16 (`2 bytes/elem`) and frees **`~10.7 GiB` VRAM** for KV headroom or P2 hot-expert pools.
   - Check `/h/sglang-qsa/python/sglang/srt/layers/moe/musa_prefill_opt.py` Section 1 (`FAST_BLK32` / `FAST_FP8_GEMV=1`) and profile/tune a coalesced W8A16 Triton/MUSA block-32 FP8 GEMV specifically for `[N, K]` decode shapes on `MTT S5000` inside `BreakableCUDAGraph`.

3. **P1 — Benchmark Prebuilt `xiaotu_moe` C++ Variants + Eliminating `call=` Overhead (`14–31 ms -> ~8–15 ms`)**
   - `/h/xiaotu-llm/xiaotu_moe/build/` already contains compiled `.so` variants:
     `avx512_bf16_vbmi_mr4nr4` (currently active), `avx512_bf16_vbmi`, `avx512_bf16`, `pf`, `pf4`, `pf16`, `pf32`, `pf64`, `avx512_vnni`, `vnni`.
   - Microbenchmark `bs=1` (`T=1, K=6`) and `bs=4` (`T=4, K=6`, plus `T=16` for 4-seq MTP) across `pf/pf4/pf16/pf32` and `XIAOTU_MOE_SPIN_IDLE_US` tuning on offline dual-socket host before restarting server.
   - Check `L38` / scheduler `rest=` (~`8 ms/step`) and remove unnecessary per-layer `DECODE_TIMING` checks / Python overhead around `_engine_decode` when `DECODE_TIMING=0`.

4. **P2 — Compressor `c1`/`c2` (`L2, L8, L14, L20`) + `mhc_combine + RMSNorm` Fusion**
   - Even after `dec10` indexer fix, `[lsync]` shows `L2/L8 = 1.20 ms`, `L20 = 1.01 ms`, `L14 = 1.56 ms` (vs `0.62 ms` normal layers -> `~2.5 ms/step` extra GPU time on compressor layers) plus `mhc_combine + RMSNorm` (`~3.0 ms/step` across 80 calls).

5. **P2 — Revisit `HotExpertPool` Only With Larger Pool Size & C++ Zero-Overhead Dispatch**
   - Only worthwhile after P1 frees `~10.7 GiB` on top of the current `44.31 GB` free VRAM so `S >= 48–64` per layer fits, AND slot lookup + `tok/slot/wt` packing is moved into C++ inside `xiaotu_moe` (eliminating Python `.tolist()` per layer). Otherwise keep `HOT_EXPERTS_PER_LAYER=0`.
