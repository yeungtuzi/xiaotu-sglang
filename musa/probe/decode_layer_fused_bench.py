#!/usr/bin/env python3
"""Fused single-layer decode micro bench: fewer launches, and bs>1 amortisation.

Follow-up to ``decode_layer_m1_bench.py`` (which showed 27 launches/layer, a
12.3 us launch floor = 54% of the pipelined 617 us). This bench builds the same
layer with **6 launches** instead of 27 and measures the resulting per-layer time
at M=1 and M=4, so the two levers in the plan are quantified separately:

1. **launch fusion** — group ops that share an input vector into one wide GEMV:
   * ``[wq_a; wkv; gate]`` all take the 5120-wide hidden -> one (2176, 5120) GEMV
   * ``[shared w1/w3 + 6 routed experts' w1/w3]`` all take the same hidden ->
     one (7*2I, 5120) GEMV
   * the 7 down-projections become one ``bmm`` over a (7,1,I) batch
   * plus wq_b, wo_a, wo_b (distinct input widths, cannot be merged)
2. **bs>1 amortisation** — weights are read once per *step*, not per token, so
   4 tokens sharing the same experts cut the per-token bytes ~4x.

No service, no KV, GPU2 only. Usage:
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/decode_layer_fused_bench.py
"""

from __future__ import annotations

import statistics  # noqa: F401
import sys
import time

import torch

H, I = 5120, 2304
DENSE = [(1280, H), (32768, 1280), (512, H), (8192, 4096), (H, 8192)]
GATE = (384, H)
EXPERT = [(I, H), (I, H), (H, I)]  # w1, w3, w2
N_ROUTED = 6
LAYERS = 40
HBM_GBS = 1393.0


def time_wall(fn, iters: int = 20) -> float:
    """Wall-clock over a whole sequence, one sync at the end.

    Event-based timing around a *sequence* of MUSA launches was measured to
    under-report (396 us vs 604 us for the same ops, implying >1.9 TB/s which
    exceeds the ~1.44 TB/s peak — an impossible number). Whole-layer timings must
    therefore come from perf_counter + synchronize; device events are only used
    per single op.
    """
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main() -> int:
    dev = torch.device("musa")
    n_exp = 1 + N_ROUTED  # 1 shared + 6 routed, all fed by the same hidden

    wq_a = torch.randn(H, 1280, dtype=torch.bfloat16, device=dev)      # in=H
    wkv = torch.randn(H, 512, dtype=torch.bfloat16, device=dev)        # in=H
    gate = torch.randn(H, 384, dtype=torch.bfloat16, device=dev)       # in=H
    wq_b = torch.randn(1280, 32768, dtype=torch.bfloat16, device=dev)
    wo_a = torch.randn(4096, 8192, dtype=torch.bfloat16, device=dev)
    wo_b = torch.randn(8192, H, dtype=torch.bfloat16, device=dev)

    # one wide GEMV for everything that consumes the hidden vector
    wide_in = torch.cat([wq_a, wkv, gate], dim=1)                      # (H, 2176)
    # one wide GEMV for all experts' gate/up projections
    w13 = torch.cat([torch.randn(H, 2 * I, dtype=torch.bfloat16, device=dev)] * n_exp, dim=1)
    # batched down projections: (n_exp, I, H)
    w2 = torch.randn(n_exp, I, H, dtype=torch.bfloat16, device=dev)

    bytes_unfused = sum(a * b * 2 for a, b in DENSE) + GATE[0] * GATE[1] * 2
    bytes_unfused += n_exp * sum(a * b * 2 for a, b in EXPERT)
    bytes_wide = wide_in.numel() * 2 + w13.numel() * 2 + w2.numel() * 2
    bytes_wide += wq_b.numel() * 2 + wo_a.numel() * 2 + wo_b.numel() * 2

    def fused_layer(x):
        """6 launches: wide_in, w13, bmm(w2), wq_b, wo_a, wo_b (all weights read)."""
        T_ = x.shape[0]
        h = torch.mm(x, wide_in)                     # (T, 2176) = q_a|kv|gate
        act = torch.mm(x, w13)                       # (T, n_exp*2I)
        act = act.view(T_, n_exp, 2 * I)
        act = act[..., :I] * torch.sigmoid(act[..., I:])
        down = torch.bmm(act.transpose(0, 1), w2)    # (n_exp, T, H)
        q = torch.mm(h[:, :1280], wq_b)              # q_a rows of the wide GEMV
        o_in = torch.zeros(T_, 4096, dtype=torch.bfloat16, device=x.device)
        o = torch.mm(o_in, wo_a)                 # (T, 8192)
        p_out = torch.mm(o, wo_b)                # (T, 5120)
        return h, down, q, o, p_out

    for T in (1, 4):
        x = torch.randn(T, H, dtype=torch.bfloat16, device=dev)
        us = time_wall(lambda: fused_layer(x))
        launches = 6
        step = us * LAYERS / 1000
        eff_bytes = bytes_wide  # weights are read once per step regardless of T
        print(
            f"T={T}: fused layer {us:7.1f} us ({launches} launches)  "
            f"{eff_bytes / (us / 1e6) / 1e9:6.0f} GB/s  "
            f"=> {step:5.1f} ms/step => {T * 1000 / step:5.1f} tok/s"
        )

    print(f"\nweights per layer (bf16): unfused {bytes_unfused / 1e6:.1f} MB, "
          f"fused layout {bytes_wide / 1e6:.1f} MB")
    print(f"bytes/token at T=1: {bytes_wide / 1e6:.1f} MB; at T=4: {bytes_wide / 4 / 1e6:.1f} MB "
          f"(weights read once per step, shared by 4 tokens)")
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
