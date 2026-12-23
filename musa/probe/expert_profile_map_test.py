#!/usr/bin/env python3
"""Unit test: --map-log relabels the emitted hot-expert table to real layer ids.

Why: the routing dump tags each record with the *engine pointer*, and the profiler
numbers layers by order of first appearance. The hot pool, however, looks its seed
list up by the model's layer id. If the two disagree the table seeds the wrong
layers and the hit rate silently collapses to zero. `--map-log` takes the
`[xtu-map] idx=N layer_id=M` lines the engine now prints at build time and applies
that mapping when writing the table.

Runs on CPU only (no GPU, no engine, no service):
    python3 probe/expert_profile_map_test.py
"""

import pathlib
import struct
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import expert_profile as ep  # noqa: E402
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
import hot_expert_table as het  # noqa: E402

FAILED = 0


def check(name, got, want):
    global FAILED
    ok = got == want
    FAILED += not ok
    print(f"[{'OK ' if ok else 'FAIL'}] {name}: got={got!r} want={want!r}")


def write_dump(path, records):
    """records: [(tag, qlen, k, ids)]"""
    with open(path, "wb") as fh:
        for tag, qlen, k, ids in records:
            fh.write(struct.pack("<QIIQ", tag, qlen, k, 0))
            fh.write(struct.pack(f"<{len(ids)}i", *ids))


def main() -> int:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="xtmap_"))
    dump = tmp / "d.bin"
    # three "discovery" layers, in the order the engines happen to be dumped.
    # layer idx 0 -> experts 0,1 (many times); idx 1 -> 10,11; idx 2 -> 20,21
    recs = []
    for _ in range(6):
        recs.append((0xAAA0, 1, 2, [0, 1]))
        recs.append((0xBBB0, 1, 2, [10, 11]))
        recs.append((0xCCC0, 1, 2, [20, 21]))
    write_dump(dump, recs)

    # the build order says those discovery indices are really layers 2, 0, 1
    log = tmp / "server.log"
    log.write_text(
        "[xtu-map] idx=0 layer_id=2\n"
        "[xtu-map] idx=1 layer_id=0\n"
        "[xtu-map] idx=2 layer_id=1\n"
    )

    lay = ep.read_layer_map(str(log))
    check("map parsed", lay, {0: 2, 1: 0, 2: 1})

    parsed, n_dump_layers = ep.read_dump(str(dump))
    check("records parsed", len(parsed), 18)
    check("discovery layer count", n_dump_layers, 3)
    discover = sorted({r[0] for r in parsed})
    check("discovery-order layer ids", discover, [0, 1, 2])

    out = tmp / "t.xtup"
    n = ep.emit_table(parsed, 40, str(out), per_layer=2, layer_map=lay)
    check("entries written", n, 6)

    n_layers_t, entries = het.read_table(str(out))
    got = {}
    for layer, expert in entries:
        got.setdefault(layer, []).append(expert)
    got = {k: sorted(v) for k, v in got.items()}
    # discovery idx 0 (experts 0,1) must land on layer 2, and so on
    check("remap idx0->layer2", got.get(2), [0, 1])
    check("remap idx1->layer0", got.get(0), [10, 11])
    check("remap idx2->layer1", got.get(1), [20, 21])

    # without the map the table keeps discovery indices (backwards compatible)
    out2 = tmp / "t2.xtup"
    ep.emit_table(parsed, 40, str(out2), per_layer=2)
    _n2, entries2 = het.read_table(str(out2))
    check("no map keeps discovery ids", sorted({l for l, _ in entries2}), [0, 1, 2])

    import shutil

    shutil.rmtree(tmp, ignore_errors=True)
    print("ALL PASS" if not FAILED else f"{FAILED} FAILED")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
