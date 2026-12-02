#!/usr/bin/env python3
"""XTUP v0 hot-expert pin table: reader, slot allocator, seed planner.

The table is produced offline by ``probe/expert_profile.py`` (``emit_table``)
from a routing trace and consumed here to give every layer's GPU hot-expert pool
a *seed* (the experts it should hold from step 0) plus a per-layer slot count.
This replaces the previous first-come-first-served filling, which wasted the
first ``HOT_EXPERTS_WINDOW`` steps and left the pool converged on hotness seen
only in the warmup stream.

File format (little endian)::

    header  "<4sIIII"  magic=b"XTUP", version=1, n_layers, group=1024, n_entries
    body    n_entries x "<HH"  (layer_id, expert_id)   ordered by global frequency

Only ``(layer, expert)`` pairs are stored; per-layer rank follows the global
order, which is what the allocator needs.
"""

from __future__ import annotations

import argparse
import collections
import heapq
import os
import struct
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MAGIC = b"XTUP"
VERSION = 1
HEADER = struct.Struct("<4sIIII")
ENTRY = struct.Struct("<HH")
CAP_HEADER = struct.Struct("<QIIQ")
FP8_SLOT_MIB = 35.4375  # [2*I*H + H*I + scales]: 35.4 MiB/slot at H=5120, I=2304


def read_table(path: str) -> Tuple[int, List[Tuple[int, int]]]:
    """Parse a XTUP v0 file into ``(n_layers, [(layer, expert), ...])``.

    Raises ``ValueError`` on a bad magic/version or a truncated body so a stale
    or partial download cannot silently produce an empty pin set.
    """
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < HEADER.size:
        raise ValueError(f"{path}: file shorter than the XTUP header ({len(raw)} B)")
    magic, version, n_layers, _group, n_entries = HEADER.unpack_from(raw, 0)
    if magic != MAGIC:
        raise ValueError(f"{path}: bad magic {magic!r}, expected {MAGIC!r}")
    if version != VERSION:
        raise ValueError(f"{path}: unsupported version {version}, expected {VERSION}")
    expect = HEADER.size + n_entries * ENTRY.size
    if len(raw) < expect:
        raise ValueError(
            f"{path}: truncated body, header promises {n_entries} entries "
            f"({expect} B), file has {len(raw)} B"
        )
    entries: List[Tuple[int, int]] = []
    seen = set()
    for i in range(n_entries):
        layer, expert = ENTRY.unpack_from(raw, HEADER.size + i * ENTRY.size)
        if layer >= n_layers:
            raise ValueError(f"{path}: entry {i} layer {layer} >= n_layers {n_layers}")
        if (layer, expert) in seen:
            continue
        seen.add((layer, expert))
        entries.append((layer, expert))
    return n_layers, entries


def per_layer_ranking(entries: Iterable[Tuple[int, int]]) -> Dict[int, List[int]]:
    """Group ``(layer, expert)`` pairs (already in frequency order) by layer."""
    out: Dict[int, List[int]] = {}
    for layer, expert in entries:
        out.setdefault(layer, []).append(expert)
    return out


def allocate_slots(
    ranking: Dict[int, List[int]],
    n_layers: int,
    total_slots: int,
    min_slots: int = 1,
    priority: Optional[Sequence[Tuple[int, int]]] = None,
) -> Dict[int, int]:
    """Distribute a global pool budget across layers by marginal cover gain.

    ``priority`` is the global hotness order as ``(layer, expert)`` pairs (the
    XTUP file order, i.e. descending frequency). Each extra slot in a layer
    covers that layer's next-ranked expert, so the greedy step gives the next
    slot to the layer whose marginal expert comes first in ``priority``.

    Without ``priority`` the budget is split evenly: ranking layers against each
    other needs a shared scale, and defaulting to per-layer iteration order would
    silently starve every layer but the first (observed as 14% hit vs 44% for a
    uniform 8-slot split on the real ds41f trace).
    """
    if total_slots <= 0:
        return {layer: 0 for layer in range(n_layers)}

    ranked = {layer: list(ranking.get(layer, ())) for layer in range(n_layers)}
    caps = {layer: len(ranked[layer]) for layer in range(n_layers)}
    alloc = {layer: 0 for layer in range(n_layers)}

    if priority is None:
        # Even split, hottest-layer-first ordering does not apply without counts.
        remaining = total_slots
        for layer in range(n_layers):
            if remaining <= 0:
                break
            give = min(caps[layer], max(min_slots, total_slots // n_layers), remaining)
            alloc[layer] = give
            remaining -= give
        # hand out what rounding left over, round-robin over layers with room
        layer = 0
        while remaining > 0 and any(alloc[l] < caps[l] for l in range(n_layers)):
            if alloc[layer] < caps[layer]:
                alloc[layer] += 1
                remaining -= 1
            layer = (layer + 1) % n_layers
        return alloc

    order: Dict[Tuple[int, int], int] = {pair: i for i, pair in enumerate(priority)}
    spent = 0
    if min_slots > 0:
        seedable = sorted(
            (order.get((layer, ranked[layer][0]), 1 << 30), layer)
            for layer in range(n_layers)
            if caps[layer] > 0
        )
        for _, layer in seedable:
            if spent >= total_slots:
                break
            give = min(min_slots, caps[layer], total_slots - spent)
            alloc[layer] += give
            spent += give

    def next_pos(layer: int) -> Optional[int]:
        if alloc[layer] >= caps[layer]:
            return None
        return order.get((layer, ranked[layer][alloc[layer]]), 1 << 30)

    heap = []
    for layer in range(n_layers):
        pos = next_pos(layer)
        if pos is not None:
            heapq.heappush(heap, (pos, layer))
    while heap and spent < total_slots:
        _, layer = heapq.heappop(heap)
        pos = next_pos(layer)
        if pos is None:
            continue
        alloc[layer] += 1
        spent += 1
        pos = next_pos(layer)
        if pos is not None:
            heapq.heappush(heap, (pos, layer))
    return alloc


def plan_seed(
    seed_experts: Optional[Sequence[int]],
    num_slots: int,
    num_experts: int,
) -> List[int]:
    """Sanitize a seed list: in-range, de-duplicated, at most ``num_slots``.

    Order is preserved (the table is frequency-ordered), so the most frequent
    expert lands in slot 0. Invalid ids are dropped rather than raising: a table
    built for a different checkpoint must degrade, not crash the server.
    """
    if not seed_experts or num_slots <= 0:
        return []
    out: List[int] = []
    seen = set()
    for raw in seed_experts:
        try:
            expert = int(raw)
        except (TypeError, ValueError):
            continue
        if expert < 0 or expert >= num_experts or expert in seen:
            continue
        seen.add(expert)
        out.append(expert)
        if len(out) >= num_slots:
            break
    return out


def plan_from_table(
    path: str,
    n_layers: int,
    num_experts_by_layer: Dict[int, int],
    total_slots: int,
    min_slots: int = 1,
) -> Tuple[Dict[int, int], Dict[int, List[int]]]:
    """Combine parsing + allocation + seeding for the per-layer pool factory.

    Returns ``(slots_by_layer, seed_by_layer)``. Seeds are filtered against each
    layer's real expert count, so a table produced for a different checkpoint
    still pins the experts that happen to exist.
    """
    table_layers, entries = read_table(path)
    ranking = per_layer_ranking(entries)
    priority = list(entries)  # XTUP body order == descending global frequency
    if table_layers != n_layers:
        # A different layer count means the trace came from another depth; keep
        # only layers that exist on both sides.
        ranking = {l: v for l, v in ranking.items() if l < n_layers}
    alloc = allocate_slots(ranking, n_layers, total_slots, min_slots, priority=priority)
    seeds = {
        layer: plan_seed(ranking.get(layer), alloc[layer], num_experts_by_layer[layer])
        for layer in range(n_layers)
        if alloc[layer] > 0 and layer in num_experts_by_layer
    }
    return alloc, seeds


def read_capture_bin(
    paths: Sequence[str],
    n_layers: int = 40,
    max_experts: int = 384,
    max_t: int = 32,
) -> List[Tuple[int, int, List[int]]]:
    """Read XTU-RDUMP / HOT_CAPTURE_PATH binary stream(s) into ``[(layer_id, ts_ns, ids), ...]``."""
    recs: List[Tuple[int, int, List[int]]] = []
    for path in paths:
        with open(path, "rb") as f:
            raw = f.read()
        tag_map: Dict[int, int] = {}
        off = 0
        mv = memoryview(raw)
        while off + CAP_HEADER.size <= len(raw):
            tag, T, K, ts_ns = CAP_HEADER.unpack_from(mv, off)
            n = int(T) * int(K)
            if T == 0 or K == 0 or n <= 0 or T > 1_000_000 or K > 64:
                break
            need = CAP_HEADER.size + 4 * n
            if off + need > len(raw):
                break
            if int(T) <= max_t:
                if 0 <= tag < n_layers:
                    lid = int(tag)
                else:
                    lid = tag_map.setdefault(int(tag), len(tag_map))
                if 0 <= lid < n_layers:
                    raw_ids = struct.unpack_from(f"<{n}i", mv, off + CAP_HEADER.size)
                    valid = [eid for eid in raw_ids if 0 <= eid < max_experts]
                    if valid:
                        recs.append((lid, int(ts_ns), valid))
            off += need
    return recs


def write_table(
    out_path: str,
    n_layers: int,
    entries: Sequence[Tuple[int, int]],
    group: int = 1024,
) -> None:
    """Write XTUP v1 binary pin table ordered by global descending hotness."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(HEADER.pack(MAGIC, VERSION, int(n_layers), int(group), len(entries)))
        for layer_id, expert_id in entries:
            f.write(ENTRY.pack(int(layer_id), int(expert_id)))


def eval_heldout_hit_rate(
    recs: Sequence[Tuple[int, int, List[int]]],
    n_layers: int,
    budgets: Sequence[int],
    folds: int = 5,
    min_slots: int = 1,
) -> Dict[int, Tuple[float, Dict[int, int]]]:
    """K-fold held-out hit rate by splitting per-layer records before counting."""
    by_layer: Dict[int, List[List[int]]] = {l: [] for l in range(n_layers)}
    for lid, _ts, ids in recs:
        if 0 <= lid < n_layers:
            by_layer[lid].append(ids)

    results: Dict[int, Tuple[float, Dict[int, int]]] = {}
    fold_train_entries: List[List[Tuple[int, int]]] = []
    fold_test_recs: List[Dict[int, List[List[int]]]] = []
    for fold in range(folds):
        cnt: collections.Counter = collections.Counter()
        test_map: Dict[int, List[List[int]]] = {}
        for lid, steps in by_layer.items():
            for idx, ids in enumerate(steps):
                if idx % folds == fold:
                    test_map.setdefault(lid, []).append(ids)
                else:
                    for eid in ids:
                        cnt[(lid, eid)] += 1
        fold_train_entries.append([pair for pair, _ in cnt.most_common()])
        fold_test_recs.append(test_map)

    for budget in budgets:
        hits = 0
        total = 0
        last_alloc: Dict[int, int] = {}
        for fold in range(folds):
            entries = fold_train_entries[fold]
            ranking = per_layer_ranking(entries)
            alloc = allocate_slots(ranking, n_layers, budget, min_slots, priority=entries)
            pinned = {
                lid: set(ranking.get(lid, [])[: alloc.get(lid, 0)])
                for lid in range(n_layers)
            }
            for lid, steps in fold_test_recs[fold].items():
                pset = pinned.get(lid, ())
                for ids in steps:
                    for eid in ids:
                        total += 1
                        if eid in pset:
                            hits += 1
            last_alloc = alloc
        results[budget] = (hits / total if total else 0.0, last_alloc)
    return results


def build_table_from_capture(
    paths: Sequence[str],
    out_path: str,
    n_layers: int = 40,
    max_experts: int = 384,
    max_t: int = 32,
    max_entries: int = 4096,
    budgets: Sequence[int] = (400, 640, 800, 960),
    folds: int = 5,
) -> Dict[int, Tuple[float, Dict[int, int]]]:
    """Parse capture dump(s), evaluate held-out hit rates, and write XTUP table."""
    recs = read_capture_bin(paths, n_layers=n_layers, max_experts=max_experts, max_t=max_t)
    if not recs:
        raise ValueError(f"No valid decode routing records found in {paths!r}")
    cnt: collections.Counter = collections.Counter()
    seen_layers = set()
    for lid, _ts, ids in recs:
        seen_layers.add(lid)
        for eid in ids:
            cnt[(lid, eid)] += 1
    entries = [pair for pair, _ in cnt.most_common(max_entries)]
    write_table(out_path, n_layers=n_layers, entries=entries)
    print(
        f"[xtup-build] recs={len(recs)} pairs={sum(cnt.values())} layers={len(seen_layers)}/{n_layers} "
        f"unique={len(cnt)} wrote={len(entries)} -> {out_path}",
        flush=True,
    )
    res = eval_heldout_hit_rate(recs, n_layers=n_layers, budgets=budgets, folds=folds)
    for b in budgets:
        hr, alloc = res[b]
        vals = [alloc.get(l, 0) for l in range(n_layers)]
        gib = b * FP8_SLOT_MIB / 1024.0
        print(
            f"[xtup-eval] budget={b:4d} (~{gib:5.2f} GiB FP8) "
            f"{folds}-fold_hit={100.0 * hr:5.2f}% slots_min/med/max={min(vals)}/{sorted(vals)[len(vals)//2]}/{max(vals)}",
            flush=True,
        )
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & evaluate XTUP hot-expert pin table from capture dump(s)")
    ap.add_argument("captures", nargs="+", help="Input capture .bin file(s)")
    ap.add_argument("--out", required=True, help="Output .xtup file path")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--experts", type=int, default=384)
    ap.add_argument("--max-t", type=int, default=32)
    ap.add_argument("--max-entries", type=int, default=4096)
    ap.add_argument("--budgets", default="400,640,800,960")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    budgets = [int(x) for x in args.budgets.split(",") if x.strip()]
    build_table_from_capture(
        args.captures,
        args.out,
        n_layers=args.layers,
        max_experts=args.experts,
        max_t=args.max_t,
        max_entries=args.max_entries,
        budgets=budgets,
        folds=args.folds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
