"""CPU unit tests for Phase 3 optimizations (XTUP v2, water-filling slots, C++ patch idempotency)."""
from __future__ import annotations

import importlib.util
import struct
import sys
import types
from pathlib import Path
from typing import Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_xtup_v1_backward_compatibility(tmp_path) -> None:
    chm = _load_mod("cuda_hybrid_moe", REPO_ROOT / "cuda" / "a100" / "cuda_hybrid_moe.py")
    E = 16
    p = tmp_path / "seed_v1.bin"
    records = struct.pack("<HHHHHH", 0, 5, 0, 2, 1, 9)
    hdr = struct.pack("<4s4I", b"XTUP", 1, 2, E, 3)
    p.write_bytes(hdr + records)

    by_layer, counts = chm._load_xtup_seed_table_with_counts(str(p), expected_E=E)
    assert counts is None
    assert by_layer == {0: [5, 2], 1: [9]}
    assert chm._load_xtup_seed_table(str(p), expected_E=E) == by_layer


def test_xtup_v2_dump_and_parse_roundtrip(tmp_path) -> None:
    chm = _load_mod("cuda_hybrid_moe", REPO_ROOT / "cuda" / "a100" / "cuda_hybrid_moe.py")
    E = 16
    counts_l0 = [0] * E
    counts_l0[3] = 500
    counts_l0[7] = 1200
    counts_l0[11] = 50
    counts_l1 = [0] * E
    counts_l1[2] = 900
    counts_l1[15] = 100

    layers = [
        types.SimpleNamespace(
            layer_id=0,
            num_local_experts=E,
            _xts_hot_pool=types.SimpleNamespace(lifetime_counts=counts_l0),
        ),
        types.SimpleNamespace(
            layer_id=1,
            num_local_experts=E,
            _xts_hot_pool=types.SimpleNamespace(lifetime_counts=counts_l1),
        ),
    ]
    out_p = tmp_path / "seed_v2.bin"
    chm._dump_xtup_seed_table(str(out_p), layers)
    raw = out_p.read_bytes()
    magic, ver, n_layers, num_e, n_entries = struct.unpack("<4s4I", raw[:20])
    assert magic == b"XTUP" and ver == 2 and n_layers == 2 and num_e == E and n_entries == 5

    by_layer, parsed_counts = chm._load_xtup_seed_table_with_counts(str(out_p), expected_E=E)
    assert by_layer == {0: [7, 3, 11], 1: [2, 15]}
    assert parsed_counts is not None
    assert parsed_counts[0] == counts_l0
    assert parsed_counts[1] == counts_l1
    assert chm._load_xtup_seed_table(str(out_p), expected_E=E) == by_layer


def test_plan_per_layer_hot_slots_water_filling(monkeypatch) -> None:
    chm = _load_mod("cuda_hybrid_moe", REPO_ROOT / "cuda" / "a100" / "cuda_hybrid_moe.py")
    E0 = 64
    layers = [types.SimpleNamespace(layer_id=i, num_local_experts=E0) for i in range(4)]

    # Layer 0: medium hot set of 18 experts (~0.053 marginal gain past slot 12)
    # Layers 1,2: flat uniform (0.0156 everywhere)
    # Layer 3: ultra-skewed to only 4 experts (0.0 marginal gain past slot 4)
    c0 = [50 if e < 18 else 1 for e in range(E0)]
    c1 = [10] * E0
    c2 = [10] * E0
    c3 = [1000 if e < 4 else 0 for e in range(E0)]
    counts: Dict[int, List[int]] = {0: c0, 1: c1, 2: c2, 3: c3}

    total_slots = 48  # avg_s = 12, s_min = 6, s_max = 21
    slots = chm._plan_per_layer_hot_slots(layers, total_slots, counts, E0)
    assert sum(slots) == total_slots
    assert all(6 <= s <= 21 for s in slots)
    assert slots[0] > 12, f"Expected skewed medium layer 0 > 12 slots, got {slots}"
    assert slots[3] == 6, f"Expected saturated top-4 layer 3 pinned at min 6 slots, got {slots}"

    def expected_hit(slot_vec: List[int]) -> float:
        tot = 0.0
        for idx, s in enumerate(slot_vec):
            arr = sorted(counts[idx], reverse=True)
            tot += sum(arr[:s]) / float(sum(arr))
        return tot / len(slot_vec)

    assert expected_hit(slots) > expected_hit([12, 12, 12, 12])

    # Graceful fallbacks
    assert chm._plan_per_layer_hot_slots(layers, total_slots, None, E0) == [12, 12, 12, 12]
    monkeypatch.setenv("XTS_HOT_NONUNIFORM", "0")
    assert chm._plan_per_layer_hot_slots(layers, total_slots, counts, E0) == [12, 12, 12, 12]


def test_patch_xiaotu_moe_zen4_idempotent(tmp_path) -> None:
    px = _load_mod("patch_xiaotu_moe_zen4", REPO_ROOT / "cuda" / "a100" / "patch_xiaotu_moe_zen4.py")
    by_rel: Dict[str, List[str]] = {}
    for p in px.PATCHES:
        by_rel.setdefault(p.rel_path, []).append(p.anchor)
    for rel, anchors in by_rel.items():
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("\n// sep\n".join(anchors), encoding="utf-8")

    assert px.apply_all(tmp_path, check_only=True) == 1
    assert px.apply_all(tmp_path, check_only=False) == 0
    assert px.apply_all(tmp_path, check_only=True) == 0
    assert px.apply_all(tmp_path, check_only=False) == 0
