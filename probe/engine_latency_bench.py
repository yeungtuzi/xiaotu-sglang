#!/usr/bin/env python3
"""Latency of the ``xiaotu_moe`` engine call vs ``XIAOTU_MOE_SPIN_IDLE_US``.

Why: every hybrid decode layer pays one ``eng.cpu_prefill`` call, and the
production env sets ``XIAOTU_MOE_SPIN_IDLE_US=20000`` (20 ms) while upstream
xiaotu-llm uses 300. Worker threads spin hot for that long after a generation,
which can help latency on spaced calls (decode) or waste cores. This bench
separates the two effects:

* ``back2back``  - calls with no gap (measures pure engine throughput)
* ``spaced_1ms`` - one call every ~1 ms (emulates successive decode steps, where
  the spin window actually matters)

Pure CPU, no GPU allocation, no service. Run inside the container:

    python3 probe/engine_latency_bench.py
"""

from __future__ import annotations

import gc
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/h/xtu")

H, I, E, K, STRIDE = 5120, 2304, 384, 6, 32
VARIANT = "avx512_bf16_vbmi_mr4nr4"
SPINS = (300, 5000, 20000)
THREADS = (32, 64, 128)


def build_engine():
    import xiaotu_moe.loader as loader

    mod = loader.load(force=VARIANT)
    cfg = mod.MOEConfigV2()
    cfg.num_processes = 1
    cfg.process_id = 0
    cfg.has_gate_proj = True
    cfg.expert_num = E
    cfg.top_k = K
    cfg.hidden_size = H
    cfg.intermediate_size = I
    cfg.max_batch_size = 64
    cfg.max_num_seqs = 256
    cfg.stride = STRIDE
    cfg.group_min_len = 10
    cfg.group_max_len = 4096 + 128
    cfg.groupN = 1
    cfg.groupK = 32
    cfg.activation_type = 0
    cfg.swiglu_limit = 10.0

    w13 = np.full((E, 2 * I, H // 2), 0x22, dtype=np.uint8)
    w2 = np.full((E, H, I // 2), 0x22, dtype=np.uint8)
    s13 = np.full((E, 2 * I, H // STRIDE), 127, dtype=np.uint8)
    s2 = np.full((E, H, I // STRIDE), 127, dtype=np.uint8)
    eng = mod.MOE_MXFP4(cfg, w13, w2, s13, s2, 0, 0)
    return eng, (w13, w2, s13, s2)


def bench(eng, T: int, iters: int, gap_s: float = 0.0) -> float:
    ids = np.zeros((T, K), dtype=np.int32)
    wts = np.full((T, K), 1.0 / K, dtype=np.float32)
    x = np.random.randn(T, H).astype(np.float16).view(np.uint16)
    out = np.zeros((T, H), dtype=np.float32)
    args = (T, K, ids.ctypes.data, wts.ctypes.data, x.ctypes.data, out.ctypes.data)
    for _ in range(5):
        eng.cpu_prefill(*args)
    t0 = time.perf_counter()
    for _ in range(iters):
        eng.cpu_prefill(*args)
        if gap_s:
            time.sleep(gap_s)
    return (time.perf_counter() - t0) / iters * 1e6


def main() -> int:
    # The spaced pattern sleeps 1 ms between calls, so the *wake* latency is
    # (spaced - back_to_back - 1000 us).
    GAP_US = 1000.0
    print(
        f"{'threads':>8}{'spin_us':>9}{'T1_b2b_us':>12}{'T1_spaced_us':>14}"
        f"{'wake_us':>10}{'T6_b2b_us':>12}"
    )
    rows = []
    for threads in THREADS:
        for spin in SPINS:
            os.environ["XIAOTU_MOE_THREADS"] = str(threads)
            os.environ["XIAOTU_MOE_SPIN_IDLE_US"] = str(spin)
            eng, keep = build_engine()
            t1_b2b = bench(eng, 1, 300)
            t1_spaced = bench(eng, 1, 120, gap_s=GAP_US / 1e6)
            t6_b2b = bench(eng, 6, 150)
            wake = t1_spaced - t1_b2b - GAP_US
            rows.append((threads, spin, t1_b2b, t1_spaced, wake, t6_b2b))
            print(
                f"{threads:>8}{spin:>9}{t1_b2b:>12.1f}{t1_spaced:>14.1f}"
                f"{wake:>10.1f}{t6_b2b:>12.1f}",
                flush=True,
            )
            del eng, keep
            gc.collect()

    best = min(rows, key=lambda r: r[2] + max(r[4], 0.0))  # call + wake
    prod = next((r for r in rows if r[0] == 128 and r[1] == 20000), None)
    print(
        f"\nbest (threads, spin) by call+wake: {best[0]} / {best[1]} us -> "
        f"{best[2]:.1f} + {max(best[4], 0.0):.1f} us/layer"
    )
    if prod:
        print(
            f"production (128, 20000): {prod[2]:.1f} + {max(prod[4], 0.0):.1f} us/layer "
            f"=> saving {prod[2] + max(prod[4], 0.0) - (best[2] + max(best[4], 0.0)):.1f} us/layer, "
            f"{(prod[2] + max(prod[4], 0.0) - (best[2] + max(best[4], 0.0))) * 40 / 1000:.2f} ms/step"
        )
    ok = prod is not None
    print("ALL PASS" if ok else "1 FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
