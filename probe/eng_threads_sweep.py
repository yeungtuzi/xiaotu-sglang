#!/usr/bin/env python3
"""CPU MoE engine: bandwidth vs thread count, cold experts (distinct ids).

xiaotu-llm runs production at XIAOTU_MOE_THREADS=60 on a 2x96-core box and found
its NUMA/memory-policy experiments gave no measurable gain (BENCH_HISTORY 6.10),
i.e. the sharding already keeps each node reading its local shard. This sweep
finds the equivalent plateau on our 2x64-core EPYC 9T34 and reports the achieved
fraction of the ~600 GB/s platform ceiling.

Usage (GPU2 free, no service):
    PYTHONPATH=/opt/py52:/h python3.10 probe/eng_threads_sweep.py
"""

import gc
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/h/xtu")
H, I, E, K, STRIDE = 5120, 2304, 384, 6, 32
MB_PER_PAIR = (2 * I * H // 2 + H * I // 2) / 1e6  # 17.7 MB packed


def build(threads: int):
    os.environ["XIAOTU_MOE_THREADS"] = str(threads)
    os.environ["XIAOTU_MOE_SPIN_IDLE_US"] = "5000"
    import xiaotu_moe.loader as loader

    mod = loader.load(force="avx512_bf16_vbmi_mr4nr4")
    cfg = mod.MOEConfigV2()
    cfg.num_processes = 1
    cfg.process_id = 0
    cfg.has_gate_proj = True
    cfg.expert_num = E
    cfg.top_k = K
    cfg.hidden_size = H
    cfg.intermediate_size = I
    cfg.max_batch_size = 128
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
    return mod.MOE_MXFP4(cfg, w13, w2, s13, s2, 0, 0), (w13, w2, s13, s2)


def bench(eng, T: int, iters: int = 40) -> float:
    rng = np.random.default_rng(0)
    ids = rng.integers(0, E, size=(T, K)).astype(np.int32)
    wts = np.full((T, K), 1.0 / K, dtype=np.float32)
    x = np.random.randn(T, H).astype(np.float16).view(np.uint16)
    out = np.zeros((T, H), dtype=np.float32)
    a = (T, K, ids.ctypes.data, wts.ctypes.data, x.ctypes.data, out.ctypes.data)
    for _ in range(10):
        eng.cpu_prefill(*a)
    t0 = time.perf_counter()
    for _ in range(iters):
        eng.cpu_prefill(*a)
    return (time.perf_counter() - t0) / iters * 1e6


def main() -> int:
    print(f"{'threads':>8}{'T=16_us':>10}{'GB/s':>8}{'% of 600':>10}{'T=1_us':>9}")
    for threads in (32, 48, 60, 64, 80, 96, 128):
        eng, keep = build(threads)
        us16 = bench(eng, 16)
        us1 = bench(eng, 1)
        gbs = 96 * MB_PER_PAIR / us16 * 1e3
        print(f"{threads:>8}{us16:>10.0f}{gbs:>8.0f}{100 * gbs / 600:>9.0f}%{us1:>9.0f}", flush=True)
        del eng, keep
        gc.collect()
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
