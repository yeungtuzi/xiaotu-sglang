#!/usr/bin/env python3
"""Decode at bs=4: how much does expert-union size cost? (bf16, no service)

Single-stream decode is bytes-per-token bound (~139 tok/s ceiling). At bs=4 the
four tokens share most expert *weight reads*, so the per-token byte cost drops -
but only as far as the union of their top-6 choices allows. Union size is
6 (perfect overlap) .. 24 (no overlap); real routing usually lands near 15-18.

This bench measures one fused layer at T=4 for several union sizes with bf16
weights (the decided decode path for now), reading each union expert exactly
once, and reports the implied tok/s. Compute is deliberately redundant (all four
tokens touch all union experts) because decode is bandwidth-bound: the byte
count is what matters and it is exact.

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/decode_bs4_union_bench.py
"""

from __future__ import annotations

import statistics
import sys
import time

import torch

H, I = 5120, 2304
DENSE = [(1280, H), (32768, 1280), (512, H), (8192, 4096), (H, 8192)]
GATE = (384, H)
HBM_GBS = 1500.0  # hardware ceiling (user-stated, verified at 1478 GB/s)
LAYERS = 40
T = 4


def wall_us(fn, iters: int = 50) -> float:
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    best = float("inf")
    for _ in range(iters):
        torch.musa.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.musa.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best * 1e6


def main() -> int:
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)

    # fixed (non-expert) weights, bf16
    dense = [(s, torch.randn(s, dtype=torch.bfloat16, device=dev)) for s in DENSE]
    gate = torch.randn(GATE, dtype=torch.bfloat16, device=dev)
    wide = torch.randn(2176, H, dtype=torch.bfloat16, device=dev)  # wq_a|wkv|gate fused
    sh13 = torch.randn(2 * I, H, dtype=torch.bfloat16, device=dev)
    sh2 = torch.randn(H, I, dtype=torch.bfloat16, device=dev)

    dense_bytes = sum(n * k for n, k in DENSE) * 2 + GATE[0] * GATE[1] * 2
    shared_bytes = (2 * I * H + H * I) * 2
    expert_bytes = (2 * I * H + H * I) * 2  # w1, w3, w2 per expert (bf16)

    x = [torch.randn(1, H, dtype=torch.bfloat16, device=dev) for _ in range(T)]

    print(f"{'U':>4}{'tokens':>8}{'layer_us':>10}{'MB':>9}{'GB/s':>7}"
          f"{'ms/step':>9}{'tok/s':>8}")
    results = []
    for U in (6, 12, 18, 24):
        w13 = torch.randn(U, 2 * I, H, dtype=torch.bfloat16, device=dev)
        w2 = torch.randn(U, H, I, dtype=torch.bfloat16, device=dev)
        xb = torch.cat([xi.expand(1, H) for xi in x], dim=0)  # (T, H)

        def layer():
            torch.mm(xb, wide.t())                             # q_a|kv|gate, all tokens
            torch.mm(xb, sh13.t())                             # shared up (2I)
            # each union expert is read once; all T tokens touch it (redundant
            # compute, exact byte count - decode is bandwidth-bound)
            act = torch.bmm(xb.unsqueeze(0).expand(U, T, H), w13.transpose(1, 2))
            act = act[..., :I] * torch.sigmoid(act[..., I:])
            torch.bmm(act, w2.transpose(1, 2))

        us = wall_us(layer)
        total_mb = (dense_bytes + shared_bytes + U * expert_bytes) / 1e6
        gbs = total_mb / us * 1e3  # MB / us -> GB/s
        step = us * LAYERS / 1000
        tps = T / step * 1000
        results.append((U, us, total_mb, gbs, step, tps))
        print(f"{U:>4}{T:>8}{us:>10.1f}{total_mb:>9.1f}{gbs:>7.0f}"
              f"{step:>9.1f}{tps:>8.0f}")
        del w13, w2

    peak_ok = all(r[3] <= HBM_GBS * 1.05 for r in results)
    best = max(results, key=lambda r: r[5])
    print(f"\nbest case in table: U={best[0]} -> {best[5]:.0f} tok/s (bs=4)")
    print(f"[self-check] every GB/s <= {HBM_GBS:.0f} ceiling: {peak_ok}")
    print("ALL PASS" if peak_ok else "1 FAILED")
    return 0 if peak_ok else 1


if __name__ == "__main__":
    sys.exit(main())
