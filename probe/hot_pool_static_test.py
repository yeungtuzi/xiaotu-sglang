#!/usr/bin/env python3
"""Static pool: a routing-table-seeded pool must never rewrite its slots.

Every fill or swap is a 35.4 MB H2D copy plus a `stream.synchronize()` inside the
layer loop, which costs far more than the ~18 us a GPU pair saves over a CPU pair.
Measured on 2026-12-01: window=64 with 776 slots caused 25 swaps per 64 calls and
the per-layer CPU time went 0.35 -> 0.76 ms, i.e. the hit rate was paid for twice.

This test drives LayerHotPool.split_and_update on CPU with stubbed GPU calls and
asserts:
  * static pool (default): zero _load_slot calls and zero swaps, however many
    misses or window boundaries go by, while hits keep being served;
  * dynamic pool (static=False): fills and swaps still happen, so the old
    behaviour is intact behind the flag.

Usage: python3 probe/hot_pool_static_test.py
"""

import os
import sys
import types

os.environ.setdefault("XTS_", "")  # keep _env shim happy if imported

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

try:
    import torch  # noqa: E402
except ModuleNotFoundError:  # host-side run: the pool only needs a device token
    torch = types.SimpleNamespace(device=lambda name: name)

import hot_expert_pool as hep  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"[{'OK ' if cond else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def make_pool(num_slots=8, seeds=(0, 1, 2, 3), static=True, window=4, E=16):
    """Pool with all GPU work stubbed out (CPU-only environment)."""
    pool = hep.LayerHotPool.__new__(hep.LayerHotPool)
    pool.layer_id = 0
    pool.E = E
    pool.S = num_slots
    pool.H, pool.I = 64, 32
    pool.device = "cpu"
    pool.window = window
    pool.hyst = 0.0
    pool.max_swap = 1
    pool.max_gpu_pairs = 1 << 20
    pool.expert_of_slot = [-1] * num_slots
    pool.slot_of_expert = [-1] * E
    pool.counts = [0] * E
    pool.step_count = 0
    pool.hits = 0
    pool.total = 0
    pool.swaps = 0
    pool.seeded = 0
    pool.static = static
    pool.loads = 0

    def fake_load(slot, expert):
        pool.loads += 1
        old = pool.expert_of_slot[slot]
        if old >= 0:
            pool.slot_of_expert[old] = -1
        pool.expert_of_slot[slot] = expert
        pool.slot_of_expert[expert] = slot

    pool._load_slot = fake_load
    for slot, e in enumerate(seeds):
        fake_load(slot, e)
        pool.counts[e] += 1
        pool.seeded += 1
    pool.used_slots = pool.seeded
    pool.loads = 0  # count only runtime activity from here on
    return pool


def drive(pool, rounds=30, T=1, K=6):
    """Hits, misses and window boundaries: ids cycle over hot and cold experts."""
    hot = [pool.expert_of_slot[s] for s in range(pool.S) if pool.expert_of_slot[s] >= 0]
    cold = [e for e in range(pool.E) if pool.slot_of_expert[e] < 0]
    served = 0
    for r in range(rounds):
        ids = (hot[:3] + cold[:3])[:K]
        while len(ids) < K:
            ids.append(cold[0])
        wts = [1.0 / len(ids)] * len(ids)
        toks, slots, ws, idx = pool.split_and_update(ids, wts, T, K)
        served += len(slots)
    return served


def main() -> int:
    # 1. static pool: no loads, no swaps, hits still served
    p = make_pool(static=True)
    served = drive(p, rounds=30)
    check("static: no runtime _load_slot", p.loads == 0, f"loads={p.loads}")
    check("static: no swaps", p.swaps == 0, f"swaps={p.swaps}")
    check("static: hits still served", served > 0, f"served={served}")
    check("static: hit counter tracks", p.hits == served, f"hits={p.hits} served={served}")
    check("static: misses counted", p.total > p.hits, f"total={p.total} hits={p.hits}")

    # 2. dynamic pool keeps the old behaviour behind the flag
    q = make_pool(static=False)
    drive(q, rounds=30)
    check("dynamic: fills and/or swaps happen", (q.loads + q.swaps) > 0,
          f"loads={q.loads} swaps={q.swaps}")

    # 3. a static pool that was *not* seeded still serves nothing (documents the
    #    precondition: static only makes sense together with a table)
    r = make_pool(seeds=(), static=True)
    served_r = drive(r, rounds=5)
    check("unseeded static: refuses to fill", r.loads == 0 and served_r == 0,
          f"loads={r.loads} served={served_r}")

    print(f"\n{len(FAILS)} FAILED" if FAILS else "\nALL PASS")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
