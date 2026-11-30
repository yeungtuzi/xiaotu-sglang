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

import heapq
import struct
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MAGIC = b"XTUP"
VERSION = 1
HEADER = struct.Struct("<4sIIII")
ENTRY = struct.Struct("<HH")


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
