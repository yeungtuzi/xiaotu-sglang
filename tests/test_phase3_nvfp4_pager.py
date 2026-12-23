#!/usr/bin/env python3
"""CPU-portable unit tests for Route A Phase 3: 4 KiB NVFP4 extent packing & LRU pager."""

from __future__ import annotations

import ctypes
from dataclasses import asdict
import json
from pathlib import Path
import py_compile
import random
import sys
import tempfile
import unittest

try:
    import torch
except ImportError:  # pragma: no cover - local CPU test host has stdlib only
    torch = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
M1000_DIR = REPO_ROOT / "musa" / "m1000"
if str(M1000_DIR) not in sys.path:
    sys.path.insert(0, str(M1000_DIR))

from nvfp4_expert_pager import (  # noqa: E402
    LruSlotTable,
    Nvfp4PagedExpertCache,
    load_extent_manifest,
)
from pack_nvfp4_extents import (  # noqa: E402
    ALIGN_BYTES,
    FORMAT_VERSION,
    MAGIC,
    compute_nvfp4_extent_layout,
    encode_expert_record,
    fast_edge_sha256,
)


def _rand_bytes(rng: random.Random, n: int, lo: int = 0, hi: int = 255) -> bytes:
    return bytes(rng.randint(lo, hi) for _ in range(n))


def _create_synthetic_pack(pack_dir: Path, *, num_layers: int = 2, num_experts: int = 12, H: int = 128, I: int = 64):
    layout = compute_nvfp4_extent_layout(H, I, group_size=16, align_bytes=ALIGN_BYTES)
    pack_dir.mkdir(parents=True, exist_ok=True)
    layers_meta = {}
    expected = {}
    rec_buf = bytearray(layout.stride_bytes)
    for lid in range(num_layers):
        fpath = pack_dir / f"layer-{lid:02d}.bin"
        with open(fpath, "wb") as wf:
            for eid in range(num_experts):
                rng = random.Random(lid * 1000 + eid)
                gw = _rand_bytes(rng, I * (H // 2))
                uw = _rand_bytes(rng, I * (H // 2))
                dw = _rand_bytes(rng, H * (I // 2))
                gs = _rand_bytes(rng, I * (H // 16), 1, 120)
                us = _rand_bytes(rng, I * (H // 16), 1, 120)
                ds = _rand_bytes(rng, H * (I // 16), 1, 120)
                g_gs = float(1.0 + 0.01 * eid)
                u_gs = float(2.0 + 0.01 * eid)
                d_gs = float(0.5 + 0.02 * eid)
                encode_expert_record(layout, gw, uw, dw, gs, us, ds, g_gs, u_gs, d_gs, out_buf=rec_buf)
                wf.write(rec_buf)
                expected[(lid, eid)] = (gw + uw, dw, gs + us, ds, (g_gs, u_gs, d_gs))
        fsize, sha = fast_edge_sha256(fpath)
        layers_meta[str(lid)] = {
            "layer_id": lid,
            "file": fpath.name,
            "file_bytes": fsize,
            "edge_sha256": sha,
        }

    manifest = {
        "magic": MAGIC,
        "version": FORMAT_VERSION,
        "source_model_dir": "synthetic",
        "expert_prefix": "model.layers",
        "num_layers_total": num_layers,
        "num_experts": num_experts,
        "layout": asdict(layout),
        "layers": layers_meta,
    }
    (pack_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return layout, expected


def _slot_slice_bytes(addr: int, nbytes: int) -> bytes:
    return bytes((ctypes.c_uint8 * nbytes).from_address(addr))


class Phase3Nvfp4PagerTests(unittest.TestCase):
    def test_qwen4_exact_4k_extent_layout(self) -> None:
        lay = compute_nvfp4_extent_layout(2048, 512, group_size=16)
        self.assertEqual(lay.w13_offset, 0)
        self.assertEqual(lay.w13_bytes, 1_048_576)
        self.assertEqual(lay.w2_offset, 1_048_576)
        self.assertEqual(lay.w2_bytes, 524_288)
        self.assertEqual(lay.s13_offset, 1_572_864)
        self.assertEqual(lay.s13_bytes, 131_072)
        self.assertEqual(lay.s2_offset, 1_703_936)
        self.assertEqual(lay.s2_bytes, 65_536)
        self.assertEqual(lay.gs13_offset, 1_769_472)
        self.assertEqual(lay.gs13_bytes, 8)
        self.assertEqual(lay.gs2_offset, 1_769_480)
        self.assertEqual(lay.gs2_bytes, 4)
        self.assertEqual(lay.raw_bytes, 1_769_484)
        self.assertEqual(lay.stride_bytes, 1_773_568)
        self.assertEqual(lay.stride_bytes % 4096, 0)

    def test_lru_eviction_and_protected_experts(self) -> None:
        lru = LruSlotTable(num_slots=4)
        for slot, eid in enumerate((10, 11, 12, 13)):
            lru.commit_fill(slot, eid)
        self.assertEqual(lru.lookup(10), 0)
        self.assertEqual(lru.lookup(11), 1)
        # 12 is LRU, but protected -> 13 must be selected.
        victim = lru.select_victim(protected_experts={12})
        self.assertEqual(victim, 3)
        lru.commit_fill(victim, 99, as_prefetch=True)
        self.assertEqual(lru.evictions, 1)
        self.assertIsNone(lru.peek(13))
        self.assertEqual(lru.lookup(99), 3)
        self.assertEqual(lru.prefetch_hits, 1)

    def test_host_only_extent_paging_roundtrip_and_prefetch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pack_dir = Path(td) / "pack"
            layout, expected = _create_synthetic_pack(pack_dir, num_layers=2, num_experts=12, H=128, I=64)
            loaded_lay, manifest = load_extent_manifest(pack_dir)
            self.assertEqual(loaded_lay.stride_bytes, layout.stride_bytes)
            self.assertEqual(manifest["magic"], MAGIC)

            cache = Nvfp4PagedExpertCache(
                layer_id=0,
                pack_dir=pack_dir,
                num_slots=4,
                io_workers=2,
                max_decode_m=4,
                top_k=2,
                host_only=True,
            )
            try:
                # 1. Demand fetch [3, 7]
                ids_req = torch.tensor([[3, 7]], dtype=torch.int32) if torch is not None else [[3, 7]]
                phys = cache.resolve_and_fetch(ids_req)
                s3 = int(phys[0][0])
                s7 = int(phys[0][1])
                for eid, s_idx in ((3, s3), (7, s7)):
                    exp_w13, exp_w2, exp_s13, exp_s2, exp_gs = expected[(0, eid)]
                    a_w13, a_w2, a_s13, a_s2, _, _ = cache.bank.slot_dst_addrs(s_idx)
                    self.assertEqual(_slot_slice_bytes(a_w13, layout.w13_bytes), exp_w13)
                    self.assertEqual(_slot_slice_bytes(a_w2, layout.w2_bytes), exp_w2)
                    self.assertEqual(_slot_slice_bytes(a_s13, layout.s13_bytes), exp_s13)
                    self.assertEqual(_slot_slice_bytes(a_s2, layout.s2_bytes), exp_s2)
                    self.assertAlmostEqual(cache.bank.slot_gs(s_idx)[0], exp_gs[0], places=5)
                    self.assertAlmostEqual(cache.bank.slot_gs(s_idx)[1], exp_gs[1], places=5)
                    self.assertAlmostEqual(cache.bank.slot_gs(s_idx)[2], exp_gs[2], places=5)

                # 2. Prefetch [9, 11] while 3, 7 stay resident -> 0 demand misses
                submitted = cache.prefetch_async([9, 11], max_prefetch=2)
                self.assertEqual(submitted, 2)
                miss_before = cache.lru.misses
                pf_req = torch.tensor([[9, 11]], dtype=torch.int32) if torch is not None else [[9, 11]]
                phys2 = cache.resolve_and_fetch(pf_req)
                self.assertEqual(cache.lru.misses, miss_before)
                self.assertEqual(cache.lru.prefetch_hits, 2)
                s9, s11 = int(phys2[0][0]), int(phys2[0][1])
                a9 = cache.bank.slot_dst_addrs(s9)
                a11 = cache.bank.slot_dst_addrs(s11)
                self.assertEqual(_slot_slice_bytes(a9[0], layout.w13_bytes), expected[(0, 9)][0])
                self.assertEqual(_slot_slice_bytes(a11[1], layout.w2_bytes), expected[(0, 11)][1])

                # 3. Eviction when touching 4 fresh experts [0, 1, 2, 4] in S=4 bank
                ev_req = torch.tensor([[0, 1], [2, 4]], dtype=torch.int32) if torch is not None else [[0, 1], [2, 4]]
                _ = cache.resolve_and_fetch(ev_req)
                self.assertGreaterEqual(cache.lru.evictions, 2)
                self.assertEqual(cache.stats()["resident"], 4)
            finally:
                cache.close()
                cache.reader.close()

    def test_py_compile_and_default_paging_opt_in(self) -> None:
        for fp in (
            M1000_DIR / "pack_nvfp4_extents.py",
            M1000_DIR / "nvfp4_expert_pager.py",
            M1000_DIR / "build_overlay.py",
            M1000_DIR / "test_m1000_units.py",
        ):
            py_compile.compile(str(fp), doraise=True)

        launch_sh = (M1000_DIR / "launch_qwen4_nvfp4.sh").read_text(encoding="utf-8")
        self.assertIn('XIAOTU_EXPERT_PAGING="${XIAOTU_EXPERT_PAGING:-1}"', launch_sh)
        self.assertIn('manifest.json', launch_sh)
        self.assertIn('XIAOTU_EXPERT_PREFETCH="${XIAOTU_EXPERT_PREFETCH:-1}"', launch_sh)

        build_py = (M1000_DIR / "build_overlay.py").read_text(encoding="utf-8")
        self.assertIn('os.environ.get("XIAOTU_EXPERT_PAGING", "0") == "1"', build_py)


if __name__ == "__main__":
    unittest.main()
