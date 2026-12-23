#!/usr/bin/env python3
"""Unit test for the XTUP v0 hot-expert table reader/allocator/seed planner.

Pure CPU + stdlib; run from anywhere::

    python3 probe/hot_expert_table_test.py

Covers: round-trip against ``probe/expert_profile.emit_table``, malformed-file
rejection (bad magic / version / truncated body / layer out of range), duplicate
dedupe, per-layer ranking order, slot-budget allocation invariants, seed
sanitizing, and the combined ``plan_from_table`` path.
"""

from __future__ import annotations

import os
import pathlib
import struct
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from tools.hot_expert_table import (  # noqa: E402
    HEADER,
    allocate_slots,
    per_layer_ranking,
    plan_from_table,
    plan_seed,
    read_table,
)

import probe.expert_profile as ep  # noqa: E402


def main() -> int:
    failed = 0

    def check(name, cond, detail=""):
        nonlocal failed
        failed += not cond
        print(f"[{'OK ' if cond else 'FAIL'}] {name}{'' if cond else f' :: {detail}'}")

    tmp = tempfile.mkdtemp(prefix="xtup_test_")
    recs = [
        (0, 0, [5, 7, 7, 9]),
        (1, 0, [3, 5]),
        (2, 0, [1, 1, 1]),
    ]
    path = os.path.join(tmp, "t.tup")
    n = ep.emit_table(recs, n_layers=4, path=path)
    check("emit_table entry count", n == 6, n)

    n_layers, entries = read_table(path)
    check("read_table n_layers", n_layers == 4, n_layers)
    check("reader preserves frequency order", entries[:2] == [(2, 1), (0, 7)], entries[:2])
    check("reader dedupes pairs", len(entries) == len(set(entries)), entries)

    ranking = per_layer_ranking(entries)
    check("ranking groups by layer", sorted(ranking) == [0, 1, 2], sorted(ranking))
    check("ranking keeps order within layer", ranking[0] == [7, 5, 9], ranking[0])

    # malformed inputs
    def write_raw(name, payload):
        p = os.path.join(tmp, name)
        with open(p, "wb") as f:
            f.write(payload)
        return p

    bad_magic = write_raw("bad_magic.tup", struct.pack("<4sIIII", b"XTUQ", 1, 4, 1024, 0))
    bad_version = write_raw("bad_ver.tup", struct.pack("<4sIIII", b"XTUP", 2, 4, 1024, 0))
    truncated = write_raw("trunc.tup", struct.pack("<4sIIII", b"XTUP", 1, 4, 1024, 3) + struct.pack("<HH", 0, 1))
    out_of_range = write_raw(
        "range.tup", struct.pack("<4sIIII", b"XTUP", 1, 4, 1024, 1) + struct.pack("<HH", 9, 1)
    )
    short = write_raw("short.tup", b"XT")

    for name, p in [
        ("bad magic rejected", bad_magic),
        ("bad version rejected", bad_version),
        ("truncated body rejected", truncated),
        ("layer out of range rejected", out_of_range),
        ("short file rejected", short),
    ]:
        try:
            read_table(p)
            check(name, False, "no exception")
        except ValueError:
            check(name, True)

    # allocation invariants
    synth = {
        0: list(range(10, 0, -1)),  # hottest layer: 10 experts
        1: [20, 21, 22],
        2: [],
        3: list(range(30, 34)),
    }
    for budget in (0, 1, 5, 9, 20):
        alloc = allocate_slots(synth, 4, budget, min_slots=1)
        total = sum(alloc.values())
        expect = 0 if budget == 0 else min(budget, sum(len(v) for v in synth.values()))
        check(f"alloc budget={budget} spends <= budget", total <= max(budget, 0), total)
        check(f"alloc budget={budget} fills to cap", total == expect, f"{total} vs {expect}")
        check(
            f"alloc budget={budget} respects caps",
            all(alloc[l] <= len(synth[l]) for l in synth),
            alloc,
        )
    # Without a global priority the budget must be split evenly; a per-layer
    # iteration order would starve every layer but the first (measured 14% hit vs
    # 44% on the real trace before this was fixed).
    even = allocate_slots(synth, 4, 8, min_slots=1)
    nonempty = [even[l] for l in synth if synth[l]]
    check("no priority -> even split", max(nonempty) - min(nonempty) <= 1, even)

    prio = [(0, e) for e in synth[0]] + [(1, e) for e in synth[1]] + [(3, e) for e in synth[3]]
    greedy = allocate_slots(synth, 4, 8, min_slots=1, priority=prio)
    check("greedy respects budget", sum(greedy.values()) <= 8, greedy)
    check("greedy respects caps", all(greedy[l] <= len(synth[l]) for l in synth), greedy)
    check("greedy gives the hottest layer the most slots", greedy[0] >= greedy[1], greedy)
    check(
        "greedy covers at least as much as even",
        sum(min(greedy[l], len(synth[l])) for l in synth)
        >= sum(min(even[l], len(synth[l])) for l in synth) - 1,
        f"{greedy} vs {even}",
    )

    # seed planning
    check("seed filters out-of-range", plan_seed([3, 999, -1, 4], 5, 5) == [3, 4])
    check("seed dedupes keeping order", plan_seed([7, 7, 2], 5, 8) == [7, 2])
    check("seed truncates to slots", plan_seed([1, 2, 3], 2, 8) == [1, 2])
    check("seed empty on zero slots", plan_seed([1, 2], 0, 8) == [])
    check("seed empty on None", plan_seed(None, 4, 8) == [])

    # end-to-end
    slots, seeds = plan_from_table(
        path, n_layers=4, num_experts_by_layer={0: 384, 1: 384, 2: 384, 3: 384}, total_slots=5
    )
    check("plan allocates all layers (min_slots)", all(slots[l] >= 1 for l in range(3)), slots)
    check("plan seeds match slot counts", all(len(seeds[l]) <= slots[l] for l in seeds), seeds)
    check("plan seeds hottest first", seeds[2] == [1], seeds[2])

    # table for a different depth: only shared layers kept
    slots_b, seeds_b = plan_from_table(
        path, n_layers=2, num_experts_by_layer={0: 384, 1: 384}, total_slots=4
    )
    check("plan tolerates layer-count mismatch", set(seeds_b) <= {0, 1}, seeds_b)

    print("ALL PASS" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
