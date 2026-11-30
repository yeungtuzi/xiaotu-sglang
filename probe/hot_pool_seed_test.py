#!/usr/bin/env python3
"""Unit test for LayerHotPool seeding (offline, CPU tensors, no service).

The pool's real slot load goes through MUSA + a Triton MXFP4->FP8 unpack; this
test patches ``_load_slot`` to record placements, so the *bookkeeping* contract
is verified without a GPU: which expert lands in which slot, how many slots are
occupied, the seeded prior on the hotness counters, and that the later
split/swap paths stay consistent with a pre-seeded pool.

Run inside the container (needs torch):

    python3 probe/hot_pool_seed_test.py
"""

from __future__ import annotations

import pathlib
import sys

import torch

_REPO = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, _REPO)
sys.path.insert(0, "/h")

try:  # repo layout
    from tools.hot_expert_pool import LayerHotPool  # noqa: E402
except ImportError:  # container layout
    try:
        from hot_expert_pool import LayerHotPool  # noqa: E402
    except ImportError:
        from sglang.srt.layers.moe.hot_expert_pool import LayerHotPool  # noqa: E402

E, H, I = 8, 64, 32

# The real loader H2D-copies and runs a Triton unpack kernel. Record placements
# instead so the bookkeeping contract can be tested without a GPU context.
def _fake_load_slot(self, slot, expert_id):
    self.expert_of_slot[slot] = expert_id
    self.slot_of_expert[expert_id] = slot


LayerHotPool._load_slot = _fake_load_slot


def make_pool(seed, slots=3, prior=1, window=0):
    """Construct a pool on CPU with a recording (never real) slot loader."""
    pool = LayerHotPool(
        layer_id=0,
        num_experts=E,
        num_slots=slots,
        H=H,
        I=I,
        device=torch.device("cpu"),
        w13_cpu=torch.zeros((E, 2 * I, H // 2), dtype=torch.uint8),
        w2_cpu=torch.zeros((E, H, I // 2), dtype=torch.uint8),
        s13_u8_cpu=torch.zeros((E, 2 * I, H // 32), dtype=torch.uint8),
        s2_u8_cpu=torch.zeros((E, H, I // 32), dtype=torch.uint8),
        window=window,
        seed_experts=seed,
        seed_prior=prior,
    )
    return pool


def main() -> int:
    failed = 0

    def check(name, got, want):
        nonlocal failed
        ok = got == want
        failed += not ok
        print(f"[{'OK ' if ok else 'FAIL'}] {name}: got={got!r} want={want!r}")

    pool = make_pool([5, 2])
    check("seeded slots occupied", pool.used_slots, 2)
    check("seed order preserved", [pool.expert_of_slot[0], pool.expert_of_slot[1]], [5, 2])
    check("reverse map filled", [pool.slot_of_expert[5], pool.slot_of_expert[2]], [0, 1])
    check("seeded prior applied", [pool.counts[5], pool.counts[2]], [1, 1])
    check("seeded counter", pool.seeded, 2)

    # invalid seeds are dropped, not fatal
    pool_bad = make_pool([5, 99, -3, 5])
    check("out-of-range seeds dropped", pool_bad.used_slots, 1)
    check("duplicate seeds dropped", pool_bad.seeded, 1)

    # more seeds than slots: only num_slots are loaded
    pool_many = make_pool(list(range(E)), slots=3)
    check("seed list capped by slots", pool_many.used_slots, 3)

    # a seeded expert counts as a hit, an unseeded one fills the next free slot
    ids = [5, 5, 7]  # 2 hits on the seeded 5, one miss on 7
    gpu_toks, gpu_slots, gpu_wts, hit_idx = pool.split_and_update(
        ids, [1.0, 1.0, 1.0], T=3, K=1
    )
    check("seeded expert hits", hit_idx, [0, 1])
    check("gpu slots of hits", gpu_slots, [0, 0])
    check("miss fills free slot", pool.slot_of_expert[7], 2)
    check("used_slots after miss", pool.used_slots, 3)

    # capacity cap keeps the hit list bounded without corrupting bookkeeping
    pool_cap = make_pool([5, 2])
    toks, slots, wts, hits = pool_cap.split_and_update([5, 2, 5], [1.0] * 3, T=3, K=1, max_gpu_pairs=1)
    check("max_gpu_pairs caps hits", len(toks), 1)

    print("ALL PASS" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
