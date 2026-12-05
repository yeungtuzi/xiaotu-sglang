#!/usr/bin/env python3
"""NUMA topology inspector & memory guard for multi-socket/AMD NPS4 deployments.

Prevents silent OOM or Swap thrashing when launching memory-heavy inference processes
(e.g. DeepSeek-V4.1-Flash host Engram tables + CPU MoE weights + KV offload) on AMD EPYC
machines whose default BIOS `NPS4` splits each socket into 4 NUMA nodes.

Pure Python 3.10+ standard library only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Literal, Sequence

NumaPolicy = Literal["auto", "membind", "interleave", "preferred", "none"]


@dataclass(frozen=True)
class NumaNodeInfo:
    node_id: int
    total_gib: float
    free_gib: float
    cpus: tuple[int, ...] = ()


@dataclass(frozen=True)
class NumaTopology:
    nodes: dict[int, NumaNodeInfo]
    distances: dict[int, dict[int, int]] = field(default_factory=dict)

    @property
    def total_gib(self) -> float:
        return round(sum(n.total_gib for n in self.nodes.values()), 2)

    @property
    def node_ids(self) -> list[int]:
        return sorted(self.nodes.keys())


def parse_numactl_hardware(text: str) -> NumaTopology:
    """Parse `numactl -H` output into structured NUMA node capacities and distances."""
    cpus_map: dict[int, tuple[int, ...]] = {}
    size_map: dict[int, float] = {}
    free_map: dict[int, float] = {}
    distances: dict[int, dict[int, int]] = {}

    in_dist = False
    dist_cols: list[int] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("node distances:"):
            in_dist = True
            dist_cols = []
            continue

        if in_dist:
            if line.startswith("node"):
                dist_cols = [int(tok) for tok in line.split()[1:]]
                continue
            m_row = re.match(r"^(\d+):\s*(.+)$", line)
            if m_row and dist_cols:
                src = int(m_row.group(1))
                vals = [int(v) for v in m_row.group(2).split()]
                distances[src] = {col: val for col, val in zip(dist_cols, vals)}
                continue
            in_dist = False

        m_cpus = re.match(r"^node\s+(\d+)\s+cpus:\s*(.*)$", line)
        if m_cpus:
            nid = int(m_cpus.group(1))
            rest = m_cpus.group(2).strip()
            cpus_map[nid] = tuple(int(c) for c in rest.split()) if rest else ()
            continue

        m_size = re.match(r"^node\s+(\d+)\s+size:\s*(\d+)\s*(MB|MiB|GB|GiB)$", line, re.IGNORECASE)
        if m_size:
            nid = int(m_size.group(1))
            val = float(m_size.group(2))
            unit = m_size.group(3).lower()
            size_map[nid] = round(val / 1024.0 if unit in ("mb", "mib") else val, 2)
            continue

        m_free = re.match(r"^node\s+(\d+)\s+free:\s*(\d+)\s*(MB|MiB|GB|GiB)$", line, re.IGNORECASE)
        if m_free:
            nid = int(m_free.group(1))
            val = float(m_free.group(2))
            unit = m_free.group(3).lower()
            free_map[nid] = round(val / 1024.0 if unit in ("mb", "mib") else val, 2)
            continue

    all_ids = sorted(set(cpus_map) | set(size_map) | set(free_map))
    nodes = {
        nid: NumaNodeInfo(
            node_id=nid,
            total_gib=size_map.get(nid, 0.0),
            free_gib=free_map.get(nid, 0.0),
            cpus=cpus_map.get(nid, ()),
        )
        for nid in all_ids
    }
    return NumaTopology(nodes=nodes, distances=distances)


def _fallback_proc_meminfo() -> NumaTopology:
    total_kib = 0.0
    avail_kib = 0.0
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                total_kib = float(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kib = float(line.split()[1])
    total_gib = round(total_kib / (1024.0 * 1024.0), 2)
    free_gib = round(avail_kib / (1024.0 * 1024.0), 2)
    return NumaTopology(nodes={0: NumaNodeInfo(node_id=0, total_gib=total_gib, free_gib=free_gib, cpus=())})


def detect_local_topology() -> NumaTopology:
    """Detect local NUMA topology via `numactl -H`, falling back to `/proc/meminfo`."""
    try:
        proc = subprocess.run(
            ["numactl", "-H"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            topo = parse_numactl_hardware(proc.stdout)
            if topo.nodes:
                return topo
    except (OSError, subprocess.SubprocessError):
        pass
    return _fallback_proc_meminfo()


def detect_socket_groups(topo: NumaTopology) -> list[list[int]]:
    """Group NUMA nodes by physical socket using NUMA distance matrix.

    Distinguishes AMD EPYC NPS4/NPS2 intra-socket quadrant distances (typically < 20,
    e.g. 12) from cross-socket distances (typically >= 20, e.g. 21 or 32).
    """
    node_ids = topo.node_ids
    if len(node_ids) <= 1:
        return [node_ids] if node_ids else []
    if not topo.distances or not all(nid in topo.distances for nid in node_ids):
        return [[nid] for nid in node_ids]

    off_dists = [
        topo.distances[i][j]
        for i in node_ids
        for j in node_ids
        if i != j and j in topo.distances.get(i, {})
    ]
    if not off_dists:
        return [[nid] for nid in node_ids]

    min_off = min(off_dists)
    max_off = max(off_dists)
    # Intra-socket NUMA sub-nodes (NPS2/NPS4) have distance strictly < 20 (typically 12)
    # and strictly lower than cross-socket distance when multiple sockets exist.
    intra_cutoff = 19 if min_off == max_off else min(19, max_off - 1)

    adj: dict[int, set[int]] = {nid: {nid} for nid in node_ids}
    for i in node_ids:
        for j in node_ids:
            if i != j and topo.distances.get(i, {}).get(j, 999) <= intra_cutoff:
                adj[i].add(j)

    visited: set[int] = set()
    groups: list[list[int]] = []
    for nid in node_ids:
        if nid in visited:
            continue
        comp: list[int] = []
        stack = [nid]
        visited.add(nid)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        groups.append(sorted(comp))
    return groups


@dataclass(frozen=True)
class GuardResult:
    instance_name: str
    policy_used: str
    selected_nodes: tuple[int, ...]
    socket_groups: list[list[int]]
    available_gib: float
    planned_total_gib: float
    projected_headroom_gib: float
    numactl_cmd_prefix: list[str]
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class InstanceMemBudget:
    instance_name: str
    numa_nodes: tuple[int, ...] | None = None
    planned_weights_gib: float = 0.0
    planned_kv_offload_gib: float = 0.0
    process_overhead_gib: float = 24.0
    min_headroom_gib: float = 32.0
    policy: NumaPolicy = "auto"

    @property
    def planned_total_gib(self) -> float:
        return round(
            float(self.planned_weights_gib)
            + float(self.planned_kv_offload_gib)
            + float(self.process_overhead_gib),
            2,
        )

    def evaluate(self, topo: NumaTopology) -> GuardResult:
        if not topo.nodes:
            raise ValueError("empty NUMA topology")
        if self.planned_weights_gib < 0 or self.planned_kv_offload_gib < 0 or self.process_overhead_gib < 0:
            raise ValueError("memory budget terms must be nonnegative")

        socket_groups = detect_socket_groups(topo)
        requested = tuple(self.numa_nodes) if self.numa_nodes is not None else tuple(topo.node_ids)
        for nid in requested:
            if nid not in topo.nodes:
                raise ValueError(f"{self.instance_name}: requested NUMA node {nid} missing from {topo.node_ids}")

        planned = self.planned_total_gib
        avail = round(sum(topo.nodes[nid].total_gib for nid in requested), 2)
        headroom = round(avail - planned, 2)
        notes: list[str] = []

        if self.policy == "none":
            host_avail = topo.total_gib
            host_headroom = round(host_avail - planned, 2)
            if host_headroom < self.min_headroom_gib:
                raise ValueError(
                    f"{self.instance_name} mem_guard violation (policy=none): planned={planned} GiB "
                    f"on {host_avail} GiB host leaves {host_headroom} GiB < min_headroom={self.min_headroom_gib} GiB"
                )
            return GuardResult(
                instance_name=self.instance_name,
                policy_used="none",
                selected_nodes=tuple(topo.node_ids),
                socket_groups=socket_groups,
                available_gib=host_avail,
                planned_total_gib=planned,
                projected_headroom_gib=host_headroom,
                numactl_cmd_prefix=[],
                notes=["NUMA pinning disabled (policy=none)"],
            )

        selected = requested
        policy_used: str = self.policy

        if self.policy == "auto":
            if headroom >= self.min_headroom_gib:
                policy_used = "membind" if len(selected) == 1 else "interleave"
            else:
                # Expand a single-node selection to its full socket group (handles AMD EPYC NPS4/NPS2).
                expanded: set[int] = set(selected)
                for grp in socket_groups:
                    if any(nid in grp for nid in selected):
                        expanded.update(grp)
                expanded_nodes = tuple(sorted(expanded))
                exp_avail = round(sum(topo.nodes[nid].total_gib for nid in expanded_nodes), 2)
                exp_headroom = round(exp_avail - planned, 2)
                if len(expanded_nodes) > len(selected) and exp_headroom >= self.min_headroom_gib:
                    notes.append(
                        f"Expanded {list(selected)} ({avail} GiB) to full socket group {list(expanded_nodes)} "
                        f"({exp_avail} GiB) with interleave to avoid NPS sub-node OOM"
                    )
                    selected = expanded_nodes
                    avail = exp_avail
                    headroom = exp_headroom
                    policy_used = "interleave"
                else:
                    raise ValueError(
                        f"{self.instance_name} mem_guard violation (policy=auto): planned={planned} GiB "
                        f"requires >= {planned + self.min_headroom_gib:.2f} GiB (incl. {self.min_headroom_gib} GiB headroom), "
                        f"but selected nodes {list(selected)} provide {avail} GiB and socket group "
                        f"{list(expanded_nodes)} provides {exp_avail} GiB (headroom {exp_headroom} GiB)"
                    )
        else:
            if headroom < self.min_headroom_gib:
                hint = ""
                for grp in socket_groups:
                    if len(grp) > len(selected) and any(nid in grp for nid in selected):
                        grp_gib = round(sum(topo.nodes[n].total_gib for n in grp), 2)
                        hint = (
                            f" Detected multi-node socket group {grp} ({grp_gib} GiB total, e.g. AMD NPS2/NPS4); "
                            f"use --interleave={','.join(map(str, grp))} or policy='auto'."
                        )
                        break
                raise ValueError(
                    f"{self.instance_name} mem_guard violation (policy={self.policy}): "
                    f"nodes {list(selected)} have {avail} GiB, planned={planned} GiB leaves "
                    f"{headroom} GiB < min_headroom={self.min_headroom_gib} GiB.{hint}"
                )

        node_spec = ",".join(str(nid) for nid in selected)
        if policy_used == "membind":
            cmd_prefix = ["numactl", f"--cpunodebind={node_spec}", f"--membind={node_spec}"]
        elif policy_used == "interleave":
            cmd_prefix = ["numactl", f"--cpunodebind={node_spec}", f"--interleave={node_spec}"]
        elif policy_used == "preferred":
            cmd_prefix = ["numactl", f"--cpunodebind={node_spec}", f"--preferred={selected[0]}"]
        else:
            cmd_prefix = []

        return GuardResult(
            instance_name=self.instance_name,
            policy_used=policy_used,
            selected_nodes=selected,
            socket_groups=socket_groups,
            available_gib=avail,
            planned_total_gib=planned,
            projected_headroom_gib=headroom,
            numactl_cmd_prefix=cmd_prefix,
            notes=notes,
        )


def _parse_nodes_arg(raw: str | None) -> tuple[int, ...] | None:
    if raw is None or not raw.strip() or raw.strip().lower() in ("all", "auto"):
        return None
    return tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect NUMA topology and validate instance memory budgets.")
    parser.add_argument("--inspect", action="store_true", help="Inspect detected NUMA topology and socket groups")
    parser.add_argument("--plan", action="store_true", help="Evaluate memory budget and emit numactl prefix")
    parser.add_argument("--name", default="sglang-instance", help="Instance name for error messages")
    parser.add_argument("--nodes", default=None, help="Comma-separated NUMA node IDs (default: all)")
    parser.add_argument("--weights-gib", type=float, default=0.0, help="Host-resident weights GiB")
    parser.add_argument("--kv-gib", type=float, default=0.0, help="Host KV offload pool GiB")
    parser.add_argument("--overhead-gib", type=float, default=24.0, help="Process/pinned overhead GiB")
    parser.add_argument("--headroom-gib", type=float, default=32.0, help="Minimum free headroom GiB")
    parser.add_argument(
        "--policy",
        choices=("auto", "membind", "interleave", "preferred", "none"),
        default="auto",
        help="NUMA allocation policy (default: auto)",
    )
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    args = parser.parse_args(argv)

    topo = detect_local_topology()
    socket_groups = detect_socket_groups(topo)

    if args.inspect or not args.plan:
        info = {
            "total_gib": topo.total_gib,
            "node_count": len(topo.nodes),
            "socket_groups": socket_groups,
            "nps_hint": (
                f"NPS{max(len(g) for g in socket_groups)}"
                if socket_groups and max(len(g) for g in socket_groups) > 1
                else "NPS1"
            ),
            "nodes": {
                str(nid): {
                    "total_gib": node.total_gib,
                    "free_gib": node.free_gib,
                    "cpu_count": len(node.cpus),
                }
                for nid, node in sorted(topo.nodes.items())
            },
        }
        if not args.plan:
            if args.json:
                print(json.dumps(info, indent=2, ensure_ascii=False))
            else:
                print(f"NUMA nodes={info['node_count']} total={info['total_gib']} GiB sockets={socket_groups} ({info['nps_hint']})")
            return 0

    budget = InstanceMemBudget(
        instance_name=args.name,
        numa_nodes=_parse_nodes_arg(args.nodes),
        planned_weights_gib=args.weights_gib,
        planned_kv_offload_gib=args.kv_gib,
        process_overhead_gib=args.overhead_gib,
        min_headroom_gib=args.headroom_gib,
        policy=args.policy,
    )
    try:
        res = budget.evaluate(topo)
    except ValueError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2, ensure_ascii=False))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    out = {
        "ok": True,
        "instance_name": res.instance_name,
        "policy_used": res.policy_used,
        "selected_nodes": list(res.selected_nodes),
        "socket_groups": res.socket_groups,
        "available_gib": res.available_gib,
        "planned_total_gib": res.planned_total_gib,
        "projected_headroom_gib": res.projected_headroom_gib,
        "numactl_cmd_prefix": res.numactl_cmd_prefix,
        "notes": res.notes,
    }
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(" ".join(res.numactl_cmd_prefix) or "(no numactl prefix)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
