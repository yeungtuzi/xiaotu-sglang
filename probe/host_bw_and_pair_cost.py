#!/usr/bin/env python3
"""Corrected cost model: host DRAM bandwidth first, then per-expert-pair cost.

Why this exists (2026-11-30, user correction): an earlier version timed the CPU
engine with ``ids = zeros`` — one single expert for every pair — so the weights
stayed cache-resident and the result implied ~1.8 TB/s of host bandwidth, which
is nonsense. Host DDR is an order of magnitude below GPU HBM. This script:

1. measures host DRAM read bandwidth directly (numpy), so every later number can
   be checked against the machine's real ceiling;
2. times the CPU engine in three reuse modes:
   * ``same``    - one expert for all pairs (what the flawed run measured)
   * ``hot16``   - pairs drawn from a 16-expert hot set (models the hot pool)
   * ``cold384`` - pairs drawn uniformly from 384 experts (true DRAM cost)
3. times the GPU pool kernel and prints effective bandwidth for both paths so the
   comparison uses the same byte count per expert.

Byte counts per expert (``源码``):
  MXFP4 packed (what the CPU reads):  w13 2I*H/2 + w2 H*I/2 = 17.7 MB
  FP8 unpacked (what the GPU pool holds): w13 2I*H + w2 H*I = 35.4 MB (+ scales)

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/host_bw_and_pair_cost.py
"""

from __future__ import annotations

import gc
import os
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/h/xtu")
for _p in ("/h", "/h/sglang-qsa/python"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

H, I, E, K, STRIDE = 5120, 2304, 384, 6, 32
SLOTS = 16
VARIANT = "avx512_bf16_vbmi_mr4nr4"
MB_PACKED = (2 * I * H / 2 + H * I / 2) / 1e6  # 17.7 MB
MB_FP8 = (2 * I * H + H * I) / 1e6  # 35.4 MB (+ scales, ignored)


def host_bw_gbs(arrays_mb: int = 512, iters: int = 5) -> float:
    """Read-bandwidth ceiling of host DRAM (numpy, single thread pool)."""
    n = arrays_mb * 1024 * 1024 // 4
    a = np.ones(n, dtype=np.float32)
    a.sum()  # fault in
    best = float("inf")
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = float(a.sum())
        best = min(best, time.perf_counter() - t0)
    del a
    gc.collect()
    return arrays_mb / 1024 / best  # GiB/s -> use GB/s below


def build_cpu_engine():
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
    return mod.MOE_MXFP4(cfg, w13, w2, s13, s2, 0, 0), (w13, w2, s13, s2)


def bench_cpu(eng, pairs: int, mode: str, iters: int = 200) -> float:
    rng = np.random.default_rng(0)
    T = 1
    x = np.random.randn(T, H).astype(np.float16).view(np.uint16)
    out = np.zeros((T, H), dtype=np.float32)
    wts = np.full((T, pairs), 1.0 / pairs, dtype=np.float32)
    if mode == "same":
        ids = np.zeros((T, pairs), dtype=np.int32)
    elif mode == "hot16":
        ids = rng.integers(0, SLOTS, size=(T, pairs)).astype(np.int32)
    else:  # cold384
        ids = rng.integers(0, E, size=(T, pairs)).astype(np.int32)
    args = (T, pairs, ids.ctypes.data, wts.ctypes.data, x.ctypes.data, out.ctypes.data)
    for _ in range(20):
        eng.cpu_prefill(*args)
    t0 = time.perf_counter()
    for _ in range(iters):
        eng.cpu_prefill(*args)
    return (time.perf_counter() - t0) / iters * 1e6


def make_pool():
    from sglang.srt.layers.moe.hot_expert_pool import LayerHotPool

    pool = LayerHotPool(
        layer_id=0,
        num_experts=E,
        num_slots=SLOTS,
        H=H,
        I=I,
        device=torch.device("musa"),
        w13_cpu=torch.zeros((E, 2 * I, H // 2), dtype=torch.uint8),
        w2_cpu=torch.zeros((E, H, I // 2), dtype=torch.uint8),
        s13_u8_cpu=torch.zeros((E, 2 * I, H // STRIDE), dtype=torch.uint8),
        s2_u8_cpu=torch.zeros((E, H, I // STRIDE), dtype=torch.uint8),
        seed_experts=list(range(SLOTS)),
    )
    return pool


def bench_gpu(pool, pairs: int, iters: int = 200) -> float:
    from sglang.srt.layers.moe.hot_expert_pool import launch_gpu_hot_experts

    x = torch.randn(1, H, dtype=torch.bfloat16, device="musa")
    toks = [0] * pairs
    slots = list(range(min(pairs, SLOTS)))
    wts = [1.0 / pairs] * pairs
    for _ in range(20):
        out, ev = launch_gpu_hot_experts(pool, x, toks, slots, wts, T=1)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out, ev = launch_gpu_hot_experts(pool, x, toks, slots, wts, T=1)
        ev.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main() -> int:
    bw = host_bw_gbs()
    print(f"host DRAM read ceiling (numpy, 512 MB): {bw:.1f} GB/s\n")
    print(f"bytes per expert: packed {MB_PACKED:.1f} MB (CPU reads), fp8 {MB_FP8:.1f} MB (GPU holds)\n")

    eng, keep = build_cpu_engine()
    rows = []
    for mode in ("same", "hot16", "cold384"):
        t1 = bench_cpu(eng, 1, mode)
        t6 = bench_cpu(eng, K, mode)
        marginal = (t6 - t1) / (K - 1)
        gbs = MB_PACKED / 1e3 / (marginal / 1e6)  # MB/ns -> GB/s
        rows.append((mode, t1, t6, marginal, gbs))
        print(
            f"CPU {mode:<8} T1={t1:7.1f}us  T6={t6:7.1f}us  "
            f"marginal={marginal:6.1f}us/pair  => {gbs:6.1f} GB/s effective"
        )
    del eng, keep
    gc.collect()

    pool = make_pool()
    g1 = bench_gpu(pool, 1)
    g6 = bench_gpu(pool, K)
    g_marg = (g6 - g1) / (K - 1)
    g_gbs = MB_FP8 / 1e3 / (g_marg / 1e6)
    print(
        f"GPU pool       P1={g1:7.1f}us  P6={g6:7.1f}us  "
        f"marginal={g_marg:6.1f}us/pair  => {g_gbs:6.1f} GB/s effective (fp8 bytes)"
    )

    cold = next(r for r in rows if r[0] == "cold384")
    print(
        f"\ncold-CPU vs GPU: {cold[3]:.1f} vs {g_marg:.1f} us/pair "
        f"({'CPU cheaper' if cold[3] < g_marg else 'GPU cheaper'})"
    )
    print(
        f"implied bytes match ceilings? CPU {cold[4]:.0f} GB/s vs measured {bw:.0f} GB/s host; "
        f"GPU {g_gbs:.0f} GB/s vs ~1300 GB/s HBM"
    )
    ok = bw > 50 and cold[3] > 0 and g_marg > 0
    print("ALL PASS" if ok else "1 FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
