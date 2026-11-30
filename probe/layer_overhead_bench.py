#!/usr/bin/env python3
"""Per-layer *CPU-side* overhead budget of the hybrid decode wrapper.

Everything here runs on CPU (no GPU allocation, no service): the goal is to size
the fixed cost the Python wrapper adds per layer, so item (3) of the decode plan
("compress the fixed overhead, try larger fused ops") targets measured numbers
instead of guesses.

Measured pieces (T=1, K=6, H=5120 real shapes):

* ``env``     - ``_env()`` lookups the decode path performs per layer
* ``bufs``    - ``_conv_bufs()`` dict lookups
* ``tolist``  - ``.tolist()`` on the D2H'd ids/weights (what the engine call needs)
* ``split``   - ``LayerHotPool.split_and_update`` bookkeeping at pool sizes 8/16/24
* ``wrap``    - the sum of the above (the non-GEMM, non-copy part of a layer)

Run inside the container:

    python3 probe/layer_overhead_bench.py
"""

from __future__ import annotations

import statistics
import sys
import time

import torch

for _p in ("/h", "/h/sglang-qsa/python"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:  # repo layout
    from tools.hot_expert_pool import LayerHotPool
    from tools import qfnmx_cpu_moe as eng
except ImportError:  # container layout
    from sglang.srt.layers.moe.hot_expert_pool import LayerHotPool
    from sglang.srt.layers.moe import qfnmx_cpu_moe as eng

H, K, E = 5120, 6, 384
LAYERS = 40
ENV_KEYS = (
    "DECODE_TIMING",
    "HOT_EXPERTS_ACTIVE",
    "HOT_EXPERTS_MAX_GPU",
    "HOT_EXPERTS_WINDOW",
    "XIAOTU_MOE_THREADS",
    "XIAOTU_MOE_VARIANT",
    "XTS_SPLIT_FAST",
    "XTS_QFUSED",
    "DECODE_LAYER_SYNC",
    "CPU_MOE_THREADS",
)


def _fake_load_slot(self, slot, expert_id):
    self.expert_of_slot[slot] = expert_id
    self.slot_of_expert[expert_id] = slot


LayerHotPool._load_slot = _fake_load_slot


def make_pool(slots: int) -> LayerHotPool:
    return LayerHotPool(
        layer_id=0,
        num_experts=E,
        num_slots=slots,
        H=H,
        I=2304,
        device=torch.device("cpu"),
        w13_cpu=torch.zeros((E, 2 * 2304, H // 2), dtype=torch.uint8),
        w2_cpu=torch.zeros((E, H, 2304 // 2), dtype=torch.uint8),
        s13_u8_cpu=torch.zeros((E, 2 * 2304, H // 32), dtype=torch.uint8),
        s2_u8_cpu=torch.zeros((E, H, 2304 // 32), dtype=torch.uint8),
        seed_experts=list(range(min(slots, 64))),
    )


def timeit(fn, iters: int = 20000) -> float:
    fn()  # warm
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e6  # us/call


def main() -> int:
    ids_cpu = torch.randint(0, E, (1, K), dtype=torch.int32)
    wts_cpu = torch.rand(1, K, dtype=torch.float32)
    ids_flat_src = ids_cpu.reshape(-1)
    wts_flat_src = wts_cpu.reshape(-1)

    env_us = timeit(lambda: [eng._env(k, "0") for k in ENV_KEYS], iters=5000)
    bufs_us = timeit(lambda: eng._conv_bufs(1, H, K), iters=20000)
    tolist_us = timeit(lambda: (ids_flat_src.tolist(), wts_flat_src.tolist()), iters=20000)

    # split_and_update with a real-size pool; ids repeat the seeded experts so the
    # hit path (the steady state) is what gets timed.
    split = {}
    for slots in (8, 16, 24):
        pool = make_pool(slots)
        ids = [min(slots - 1, i % K) for i in range(K)]
        wts = [1.0 / K] * K
        split[slots] = timeit(
            lambda p=pool, i=ids, w=wts: p.split_and_update(i, w, T=1, K=K), iters=20000
        )

    wrap_us = env_us + bufs_us + tolist_us + split[16]
    rows = [
        ("env lookups (10 keys)", env_us),
        ("_conv_bufs lookup", bufs_us),
        (".tolist() ids+wts", tolist_us),
        ("split_and_update slots=8", split[8]),
        ("split_and_update slots=16", split[16]),
        ("split_and_update slots=24", split[24]),
        ("wrapper total @16 slots", wrap_us),
    ]
    print(f"{'piece':<28}{'us/layer':>10}{'ms/step(40L)':>14}")
    for name, us in rows:
        print(f"{name:<28}{us:>10.2f}{us * LAYERS / 1000:>14.2f}")

    # Only the wrapper floor is asserted; a regression here is a real slowdown of
    # every decode step once hot experts are enabled.
    budget_us = 40.0
    ok = wrap_us <= budget_us
    print(
        f"\n[{'OK ' if ok else 'FAIL'}] wrapper budget: {wrap_us:.1f} us/layer "
        f"<= {budget_us:.0f} us (=> {wrap_us * LAYERS / 1000:.1f} ms/step over 40 layers)"
    )
    print("ALL PASS" if ok else "1 FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
