#!/usr/bin/env python3
"""Integration test: HOT_EXPERTS_TABLE -> per-layer (slots, seeds) plan.

Offline (no service, no GPU work): writes a synthetic XTUP table, points the
engine at it through the environment, and checks that ``_hot_table_plan()``
splits the global budget per layer and orders each layer's seed by table
frequency. Also verifies the two degradation paths: no table configured, and a
corrupt table (must warn and fall back to uniform behaviour, never raise).

Run inside the container (imports the deployed engine module):

    python3 probe/hot_table_plan_test.py
"""

from __future__ import annotations

import os
import pathlib
import struct
import sys
import tempfile

_REPO = str(pathlib.Path(__file__).resolve().parent.parent)
for _p in (_REPO, "/h", "/h/sglang-qsa/python"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

HEADER = struct.Struct("<4sIIII")
ENTRY = struct.Struct("<HH")


def write_table(path, n_layers, entries):
    with open(path, "wb") as f:
        f.write(HEADER.pack(b"XTUP", 1, n_layers, 1024, len(entries)))
        for layer, expert in entries:
            f.write(ENTRY.pack(layer, expert))


def import_engine():
    # The server imports the fork module; /h/qfnmx_cpu_moe.py is a stale stub and
    # must not shadow it.
    from sglang.srt.layers.moe import qfnmx_cpu_moe as eng

    return eng


def main() -> int:
    failed = 0

    def check(name, cond, detail=""):
        nonlocal failed
        failed += not cond
        print(f"[{'OK ' if cond else 'FAIL'}] {name}{'' if cond else f' :: {detail}'}")

    eng = import_engine()
    tmp = tempfile.mkdtemp(prefix="xtplan_")

    # Layer 3 is the hottest (most entries first in the global order).
    entries = [(3, 9), (3, 8), (3, 7), (3, 6), (1, 2), (1, 1), (7, 4)]
    path = os.path.join(tmp, "t.tup")
    write_table(path, 8, entries)

    os.environ["XTS_HOT_EXPERTS_TABLE"] = path
    os.environ["XTS_HOT_EXPERTS_BUDGET"] = "5"
    os.environ["XTS_HOT_EXPERTS_MIN_PER_LAYER"] = "1"
    eng._HOT_TABLE_PLAN = None
    plan = eng._hot_table_plan()

    total = sum(slots for slots, _ in plan.values())
    check("budget respected", total == 5, total)
    check("hottest layer gets the most slots", plan[3][0] >= plan[1][0], plan)
    check("seed order follows the table", plan[3][1][:2] == [9, 8], plan[3][1])
    check("seeds never exceed slots", all(len(s) <= n for n, s in plan.values()), plan)
    check("min_slots covers quiet layers", plan[1][0] >= 1 and plan[7][0] >= 1, plan)
    check("silent layers excluded", 5 not in plan or plan[5][0] == 0, plan.get(5))

    # cached: second call must not re-read (same object identity)
    check("plan is cached", eng._hot_table_plan() is plan)

    # corrupt table -> empty plan, no exception
    bad = os.path.join(tmp, "bad.tup")
    with open(bad, "wb") as f:
        f.write(b"XTUP\x02\x00\x00\x00")
    os.environ["XTS_HOT_EXPERTS_TABLE"] = bad
    eng._HOT_TABLE_PLAN = None
    check("corrupt table degrades to empty plan", eng._hot_table_plan() == {})

    # no table -> empty plan (uniform fallback path)
    os.environ.pop("XTS_HOT_EXPERTS_TABLE", None)
    eng._HOT_TABLE_PLAN = None
    check("no table -> empty plan", eng._hot_table_plan() == {})

    print("ALL PASS" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
