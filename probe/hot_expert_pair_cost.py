#!/usr/bin/env python3
"""Marginal cost of one routed-expert pair on CPU vs on the GPU hot pool.

Decision this answers before spending a restart: the GPU already carries ~58% of
a decode step, so moving MoE pairs from CPU to GPU only helps if a GPU pair is
cheaper than the CPU pair it replaces.

* CPU side: ``eng.cpu_prefill(T=1, K=...)`` for K = 6 (today) down to 1, i.e. the
  real cost once the hot pool absorbs the hottest experts.
* GPU side: ``launch_gpu_hot_experts`` on a real 16-slot pool at the same P
  (number of pairs), timed with events on an idle GPU.

No service is started; GPU2 only (never GPU0). Run inside the container:

    MUSA_VISIBLE_DEVICES=2 python3.10 probe/hot_expert_pair_cost.py
"""

from __future__ import annotations

import sys

import numpy as np
import torch

sys.path.insert(0, "/h/xtu")
sys.path.insert(0, "/h/sglang-qsa/python")

H, I, E, K_MAX, STRIDE = 5120, 2304, 384, 6, 32
VARIANT = "avx512_bf16_vbmi_mr4nr4"
SLOTS = 16


def cpu_engine():
    import xiaotu_moe.loader as loader

    mod = loader.load(force=VARIANT)
    cfg = mod.MOEConfigV2()
    cfg.num_processes = 1
    cfg.process_id = 0
    cfg.has_gate_proj = True
    cfg.expert_num = E
    cfg.top_k = K_MAX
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
    return mod.MOE_MXFP4(cfg, w13, w2, s13, s2, 0, 0)


def bench_cpu(eng, k: int, T: int = 1, iters: int = 300) -> float:
    ids = np.zeros((T, k), dtype=np.int32)
    wts = np.full((T, k), 1.0 / k, dtype=np.float32)
    x = np.random.randn(T, H).astype(np.float16).view(np.uint16)
    out = np.zeros((T, H), dtype=np.float32)
    args = (T, k, ids.ctypes.data, wts.ctypes.data, x.ctypes.data, out.ctypes.data)
    for _ in range(5):
        eng.cpu_prefill(*args)
    import time

    s = time.perf_counter()
    for _ in range(iters):
        eng.cpu_prefill(*args)
    return (time.perf_counter() - s) / iters * 1e6


def gpu_pool():
    from sglang.srt.layers.moe.hot_expert_pool import LayerHotPool

    dev = torch.device("musa")
    return LayerHotPool(
        layer_id=0,
        num_experts=E,
        num_slots=SLOTS,
        H=H,
        I=I,
        device=dev,
        w13_cpu=torch.zeros((E, 2 * I, H // 2), dtype=torch.uint8),
        w2_cpu=torch.zeros((E, H, I // 2), dtype=torch.uint8),
        s13_u8_cpu=torch.zeros((E, 2 * I, H // STRIDE), dtype=torch.uint8),
        s2_u8_cpu=torch.zeros((E, H, I // STRIDE), dtype=torch.uint8),
        seed_experts=list(range(SLOTS)),
    )


def bench_gpu(pool, p_pairs: int, T: int = 1, iters: int = 200) -> float:
    from sglang.srt.layers.moe.hot_expert_pool import launch_gpu_hot_experts

    x = torch.randn(T, H, dtype=torch.bfloat16, device="musa")
    toks = [i % T for i in range(p_pairs)]
    slots = [i % SLOTS for i in range(p_pairs)]
    wts = [1.0 / p_pairs] * p_pairs
    for _ in range(10):
        out, ev = launch_gpu_hot_experts(pool, x, toks, slots, wts, T=T)
        ev.synchronize()
    samples = []
    import statistics

    for _ in range(iters):
        e0 = torch.musa.Event(enable_timing=True)
        e1 = torch.musa.Event(enable_timing=True)
        e0.record()
        out, ev = launch_gpu_hot_experts(pool, x, toks, slots, wts, T=T)
        ev.synchronize()
        e1.record()
        e1.synchronize()
        samples.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(samples)


def main() -> int:
    eng = cpu_engine()
    pool = gpu_pool()
    verdicts = {}
    for T in (1, 4):
        print(f"\n=== T={T} ({'bs=1' if T == 1 else 'bs=4'}) ===")
        print(f"{'pairs':>6}{'CPU_us':>10}{'CPU_us/pair':>13}{'GPU_us':>10}{'GPU_us/pair':>13}")
        cpu, gpu, pairs = {}, {}, {}
        for p in range(1, K_MAX + 1):
            n = p * T
            cpu[p] = bench_cpu(eng, p, T=T)
            gpu[p] = bench_gpu(pool, n, T=T)
            pairs[p] = n
            print(
                f"{p:>6}{cpu[p]:>10.1f}{cpu[p] / p:>13.1f}{gpu[p]:>10.1f}{gpu[p] / n:>13.1f}",
                flush=True,
            )
        dc = (cpu[K_MAX] - cpu[1]) / (K_MAX - 1)          # us per pair removed from CPU
        dg = (gpu[K_MAX] - gpu[1]) / (pairs[K_MAX] - pairs[1])  # us per pair added to GPU
        absorbed = 0.57 * (K_MAX - 1)                      # 57% of the 5 *marginal* pairs
        delta = dc * absorbed - dg * absorbed * T
        verdicts[T] = (dc, dg, delta)
        print(f"marginal per pair: CPU {dc:.1f} us  GPU {dg:.1f} us (per token-pair)")
        print(
            f"at 57% hit on {absorbed:.2f} pairs: CPU saves {dc * absorbed:.1f} us/layer, "
            f"GPU adds {dg * absorbed * T:.1f} us/layer"
        )
        print(
            f"verdict T={T}: {'WIN' if delta > 0 else 'LOSS'} "
            f"{abs(delta):.1f} us/layer, {abs(delta) * 40 / 1000:.2f} ms/step"
        )
    ok = all(v[0] > 0 for v in verdicts.values())
    print("ALL PASS" if ok else "1 FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
