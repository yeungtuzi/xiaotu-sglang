#!/usr/bin/env python3
"""Offline expert-hotness profiler for the ds41f hot-expert-pool work.

Pure CPU / no service. Ported from ``xiaotu-llm/scripts/expert_profile.py``
(2026-10-15 version) because that project already validated the statistics we
need here:

* ``coverage``      - in-sample top-N slot coverage (an upper bound)
* ``loo_hit_rate``  - k-fold held-out coverage: uses top-N of the other folds to
                      predict this fold, so it measures *predictability* rather
                      than replaying the same trace (guards against the
                      +10..20 pp self-deception noted in xiaotu-llm B394)
* ``lru_sweep``     - session-level hit rate of a (layer, expert) LRU cache at a
                      given slot capacity; the metric that actually decides the
                      VRAM budget. Optionally with a protected base set
                      (Strata shape: ``base_frac`` slots pinned, rest LRU)
* ``emit_table``    - writes a XTUP v0 pin table sorted by global frequency

Input is the engine routing dump (XTU-RDUMP stream, records of
``<QIIQ`` = tag, qlen, k, ts_ns followed by ``qlen*k`` int32 expert ids).

Calibration note (xiaotu-llm, A100, W4A16): 5 % of experts resident gave >30 %
hit rate. This project runs MXFP4 (``slot_bytes_mxfp4``) with a bigger VRAM
budget, so the curve must be re-measured here rather than scaled.

Usage::

    python3 probe/expert_profile.py --selftest
    python3 probe/expert_profile.py dump.bin --slots 8,16,24,32 --folds 10 --lru 256,512,768
    python3 probe/expert_profile.py dump.bin --emit-table /path/xtup.bin --slots 1024
"""

from __future__ import annotations

import argparse
import collections
import glob
import struct
import sys

SLOT_GIB_MXFP4 = 0.01752  # 18.81 MB per ds41f (H=5120, I=2304, gk=32) expert slot


def coverage(counter, slots):
    """Share of routed slots covered by the ``slots`` hottest experts."""
    tot = sum(counter.values()) or 1
    top = sorted(counter.values(), reverse=True)[:slots]
    return sum(top) / tot


def loo_hit_rate(all_lines, slots, folds=10):
    """k-fold held-out hit rate (dumps are the unit; never flatten first)."""
    lines = list(all_lines)
    if len(lines) < folds:
        return float("nan")
    hits = tot = 0
    for f in range(folds):
        test = lines[f::folds]
        train = (e for i, ln in enumerate(lines) if i % folds != f for e in ln)
        top = {e for e, _ in collections.Counter(train).most_common(slots)}
        hits += sum(1 for ln in test for e in ln if e in top)
        tot += sum(len(ln) for ln in test)
    return hits / tot if tot else float("nan")


def read_dump(path, decode_only=True, max_qlen=16):
    """Parse an XTU-RDUMP stream into ``[(layer, ts, ids), ...]``.

    ``tag`` (an engine pointer) identifies the module; the first-seen order over
    one rank file is the layer order. Multiple rank files are TP-redundant, so
    only the first is used (otherwise every step counts twice and a second copy
    always hits, inflating the rate).
    """
    files = sorted(glob.glob(path)) if any(c in path for c in "*?[") else [path]
    if len(files) > 1:
        print(f"[expert_profile] {len(files)} rank files, using {files[0]} only")
        files = files[:1]
    recs = []
    for fp in files:
        lay = {}
        with open(fp, "rb") as f:
            buf = f.read()
        off = 0
        while off + 24 <= len(buf):
            tag, qlen, k, ts = struct.unpack_from("<QIIQ", buf, off)
            n = qlen * k
            if n <= 0 or qlen > 1_000_000 or k > 64:
                break
            if off + 24 + 4 * n > len(buf):
                break
            ids = list(struct.unpack_from(f"<{n}i", buf, off + 24))
            off += 24 + 4 * n
            if decode_only and qlen > max_qlen:
                continue
            lay.setdefault(tag, len(lay))
            recs.append((lay[tag], ts, ids))
    recs.sort(key=lambda r: r[1])
    return recs, len(recs and set(r[0] for r in recs))


def lru_sweep(recs, caps, slot_gib=SLOT_GIB_MXFP4, base_frac=0.0, verbose=True):
    """Session-level hit rate of a (layer, expert) LRU cache per capacity."""
    cnt = collections.Counter()
    if base_frac > 0:
        cnt = collections.Counter((l, e) for l, _, ids in recs for e in ids)
    out = {}
    for cap in caps:
        base_keys = (
            {k for k, _ in cnt.most_common(int(cap * base_frac))} if base_frac else set()
        )
        cache = collections.OrderedDict()
        hits = tot = 0
        for (l, _, ids) in recs:
            for e in ids:
                key = (l, e)
                if key in base_keys or key in cache:
                    hits += 1
                    if key in cache:
                        cache.move_to_end(key)
                    continue
                tot += 1
                room = cap - len(base_keys)
                if room <= 0:
                    continue
                if len(cache) >= room:
                    cache.popitem(last=False)
                cache[key] = None
        rate = hits / (hits + tot) if hits + tot else float("nan")
        out[cap] = rate
        if verbose:
            tag = f"base={base_frac * 100:.0f}%" if base_frac else "pure-LRU"
            print(
                f"  [{tag:9s}] cap={cap:6d} slots (≈{cap * slot_gib:6.2f} GiB): "
                f"hit={rate * 100:5.1f}%"
            )
    return out



def allocate_slots(per_layer_counts, total_slots, min_slots=0):
    """Greedy marginal-gain allocation of a global slot budget across layers.

    ``per_layer_counts[l]`` = Counter(expert -> routed assignments). Adding the
    k-th slot to a layer gains that layer's k-th largest count, so repeatedly
    taking the best marginal gain is optimal for this separable objective.

    Returns ``{layer: slots}`` with ``sum(slots) == min(total_slots, E*L)``.
    """
    import heapq

    caps = {}
    gain = {}
    for layer, cnt in per_layer_counts.items():
        caps[layer] = len(cnt)
        sorted_cnt = sorted(cnt.values(), reverse=True)
        gain[layer] = lambda k, sc=sorted_cnt: sc[k] if k < len(sc) else 0

    alloc = {layer: 0 for layer in per_layer_counts}
    heap = []
    for layer in per_layer_counts:
        if min_slots > 0:
            alloc[layer] = min(min_slots, caps[layer])
        if alloc[layer] < caps[layer]:
            heapq.heappush(heap, (-gain[layer](alloc[layer]), layer))

    spent = sum(alloc.values())
    while heap and spent < total_slots:
        neg, layer = heapq.heappop(heap)
        if alloc[layer] >= caps[layer]:
            continue
        alloc[layer] += 1
        spent += 1
        if alloc[layer] < caps[layer]:
            heapq.heappush(heap, (-gain[layer](alloc[layer]), layer))
    return alloc


def read_layer_map(path):
    """Parse '[xtu-map] idx=N layer_id=M' lines -> {idx: layer_id}."""
    import re

    pat = re.compile(r"\[xtu-map\] idx=(\d+) layer_id=(\d+)")
    out = {}
    with open(path, "r", errors="ignore") as fh:
        for line in fh:
            m = pat.search(line)
            if m:
                out[int(m.group(1))] = int(m.group(2))
    return out


def emit_table(recs, n_layers, path, slots=None, per_layer=0, layer_map=None):
    """Write a XTUP v0 table: header <4sIIII + (layer u16, expert u16) entries.

    ``slots`` caps the total number of entries; ``per_layer`` instead takes the
    top-N experts *of each layer*, which is what a fixed-size per-layer pool needs
    (a global ranking would overflow some layers' pools and leave others idle).
    """
    cnt = collections.Counter()
    for (l, _, ids) in recs:
        for e in ids:
            cnt[(l, e)] += 1
    if per_layer:
        by_layer = {}
        for (l, e), c in cnt.items():
            by_layer.setdefault(l, []).append((c, e))
        entries = []
        for l in sorted(by_layer):
            top = sorted(by_layer[l], key=lambda ce: (-ce[0], ce[1]))[:per_layer]
            entries.extend(((l, e), c) for c, e in top)
    else:
        entries = sorted(cnt.items(), key=lambda kv: -kv[1])
    if slots:
        entries = entries[:slots]
    def _lid(l):
        # the dump indexes layers by discovery order; the pool needs real layer ids
        return int(layer_map.get(l, l)) if layer_map else int(l)

    with open(path + ".tmp", "wb") as f:
        f.write(struct.pack("<4sIIII", b"XTUP", 1, n_layers, 1024, len(entries)))
        for (l, e), _ in entries:
            f.write(struct.pack("<HH", _lid(l), e))
    import os

    os.replace(path + ".tmp", path)
    return len(entries)


def selftest() -> int:
    """Mechanical checks with synthetic traces (no engine, no GPU)."""
    failed = 0

    def check(name, got, want, tol=1e-9):
        nonlocal failed
        ok = (got == want) if not isinstance(got, float) else abs(got - want) <= tol
        failed += not ok
        print(f"[{'OK ' if ok else 'FAIL'}] {name}: got={got!r} want={want!r}")

    # coverage: 3 experts with counts 5/3/2 (total 10)
    c = collections.Counter({0: 5, 1: 3, 2: 2})
    check("coverage top1", coverage(c, 1), 0.5)
    check("coverage top2", coverage(c, 2), 0.8)
    check("coverage top3+", coverage(c, 9), 1.0)

    # held-out: an expert that only shows up in the test fold must be missed
    lines = [[0, 1]] * 9 + [[7, 8]]
    rate = loo_hit_rate(lines, slots=2, folds=10)
    check("loo: hot pair predicted", rate, 0.9)

    # pure LRU: cap=1 over alternating (0,0)(1,0)(0,0)... -> 0 hits afterwards
    recs = [(0, i, [0]) if i % 2 == 0 else (1, i, [0]) for i in range(10)]
    res = lru_sweep(recs, [1, 2], verbose=False)
    check("lru cap=1 (layer thrash)", res[1], 0.0)
    check("lru cap=2 keeps both", res[2], 8 / 10)

    # base set protection: identical trace, base_frac=1.0 -> everything pinned
    res = lru_sweep(recs, [2], base_frac=1.0, verbose=False)
    check("pinned base hits", res[2], 1.0)

    # allocator: layer A is twice as hot and has a long tail; layer B has one hot expert
    cnt_a = collections.Counter({0: 100, 1: 50, 2: 10, 3: 1})
    cnt_b = collections.Counter({0: 60, 1: 2})
    alloc = allocate_slots({"a": cnt_a, "b": cnt_b}, total_slots=3)
    check("alloc: 3 slots -> a=2 b=1", (alloc["a"], alloc["b"]), (2, 1), tol=0)
    alloc = allocate_slots({"a": cnt_a, "b": cnt_b}, total_slots=10)
    check("alloc: never exceeds per-layer expert count", (alloc["a"], alloc["b"]), (4, 2), tol=0)
    alloc = allocate_slots({"a": cnt_a, "b": cnt_b}, total_slots=2, min_slots=1)
    check("alloc: min_slots honoured", (alloc["a"], alloc["b"]), (1, 1), tol=0)

    print("ALL PASS" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


def layer_stats(recs):
    """Group routed ids by layer (layer identity must not be mixed)."""
    lines = collections.defaultdict(list)
    for (l, _, ids) in recs:
        lines[l].append(list(ids))
    return lines


def report(recs, slots_list, folds=10):
    """Per-layer coverage and held-out h@N, weighted by routed slots."""
    lines = layer_stats(recs)
    total = sum(len(ids) for ls in lines.values() for ids in ls) or 1
    rows = []
    for s in slots_list:
        cov_num = hold_num = hold_den = 0.0
        for l, ls in lines.items():
            cnt = collections.Counter(e for ids in ls for e in ids)
            n = sum(cnt.values())
            cov_num += coverage(cnt, s) * n
            h = loo_hit_rate(ls, s, folds=folds)
            if h == h:  # not NaN
                hold_num += h * n
                hold_den += n
        rows.append(
            (s, cov_num / total, (hold_num / hold_den) if hold_den else float("nan"))
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump", nargs="?", help="XTU-RDUMP file (glob allowed)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--slots", default="8,16,24,32", help="per-layer top-N slots")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--lru", default="", help="global LRU capacities, e.g. 256,512,768")
    ap.add_argument("--base-frac", type=float, default=0.0)
    ap.add_argument("--table-slots", type=int, default=0,
                    help="per-layer quota for --emit-table (0 = global ranking)")
    ap.add_argument("--emit-table", default="")
    ap.add_argument("--map-log", default="",
                    help="server log with '[xtu-map] idx=N layer_id=M' lines; the "
                         "dump tags records with the engine pointer and this maps the "
                         "discovery order back to real model layer ids")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--plan-balanced", default="",
                    help="write balanced hot-slot JSON quota plan minimizing sum_l max(T_gpu, T_cpu)")
    ap.add_argument("--budget", type=int, default=0,
                    help="global hot-expert slot budget for --plan-balanced (default: layers * 16)")
    ap.add_argument("--min-slots", type=int, default=1)
    ap.add_argument("--max-slots-per-layer", type=int, default=0,
                    help="optional per-layer slot cap for --plan-balanced (0 = unlimited)")
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--t-gpu-base", type=float, default=40.0)
    ap.add_argument("--t-gpu-per-expert", type=float, default=20.0)
    ap.add_argument("--t-cpu-base", type=float, default=30.0)
    ap.add_argument("--t-cpu-per-expert", type=float, default=40.0)
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if not args.dump:
        ap.error("dump file required unless --selftest")

    recs, n_layers = read_dump(args.dump)
    print(f"records={len(recs)} layers={n_layers}")
    slots = [int(s) for s in args.slots.split(",") if s]
    print(f"\nper-layer coverage (upper bound) / held-out h@N (folds={args.folds}):")
    for s, cov, hold in report(recs, slots, args.folds):
        print(f"  slots/layer={s:5d}  coverage={cov * 100:5.1f}%  held-out={hold * 100:5.1f}%")
    if args.lru:
        caps = [int(c) for c in args.lru.split(",") if c]
        print("\nsession LRU sweep (global (layer,expert) cache):")
        lru_sweep(recs, caps, base_frac=args.base_frac)
    if args.emit_table:
        _map = read_layer_map(args.map_log) if args.map_log else None
        n = emit_table(recs, args.layers, args.emit_table, slots=None,
                       per_layer=args.table_slots, layer_map=_map)
        if _map:
            print(f"layer map applied: {len(_map)} entries from {args.map_log}")
        print(f"\nwrote {n} entries to {args.emit_table}")
    if args.plan_balanced:
        from pathlib import Path

        tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from hot_expert_table import LayerCostModel, allocate_slots_balanced, save_quota_plan

        _map = read_layer_map(args.map_log) if args.map_log else None
        per_layer_counts = {l: collections.Counter() for l in range(args.layers)}
        for l, _, ids in recs:
            lid = int(_map.get(l, l)) if _map else int(l)
            if 0 <= lid < args.layers:
                per_layer_counts[lid].update(ids)
        budget = args.budget if args.budget > 0 else args.layers * 16
        max_per_layer = args.max_slots_per_layer if args.max_slots_per_layer > 0 else None
        cost_model = LayerCostModel(
            top_k=args.top_k,
            t_gpu_base_us=args.t_gpu_base,
            t_gpu_per_expert_us=args.t_gpu_per_expert,
            t_cpu_base_us=args.t_cpu_base,
            t_cpu_per_expert_us=args.t_cpu_per_expert,
        )
        alloc, summary = allocate_slots_balanced(
            per_layer_counts,
            args.layers,
            budget,
            cost_model=cost_model,
            min_slots=args.min_slots,
            max_slots_per_layer=max_per_layer,
        )
        seeds = {
            l: [
                e
                for e, _ in sorted(
                    per_layer_counts.get(l, {}).items(), key=lambda kv: (-kv[1], kv[0])
                )[: alloc.get(l, 0)]
            ]
            for l in range(args.layers)
        }
        save_quota_plan(
            args.plan_balanced,
            alloc,
            seeds,
            meta={"source": args.dump, "summary": summary},
        )
        b = summary["balanced"]
        u = summary["uniform"]
        g = summary["greedy_freq"]
        print(f"\n[balanced planner] budget={budget} used={summary['total_slots_used']}")
        print(
            f"  balanced   : step={b['step_us']:.2f} us  hit={b['hit_rate']*100:.1f}%  "
            f"avg_imbal={b['avg_imbalance_us']:.2f} us"
        )
        print(
            f"  uniform    : step={u['step_us']:.2f} us  hit={u['hit_rate']*100:.1f}%  "
            f"(balanced {summary['speedup_vs_uniform']:.2f}x faster)"
        )
        print(
            f"  greedy_freq: step={g['step_us']:.2f} us  hit={g['hit_rate']*100:.1f}%  "
            f"(balanced {summary['speedup_vs_greedy']:.2f}x faster)"
        )
        print(f"wrote balanced quota plan to {args.plan_balanced}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
