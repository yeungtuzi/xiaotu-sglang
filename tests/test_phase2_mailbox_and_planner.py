#!/usr/bin/env python3
"""Unit tests for Route A Phase 2: balanced hot-slot planner, profiler CLI, and opt-in guards."""

from __future__ import annotations

import json
from pathlib import Path
import py_compile
import re
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "musa" / "tools"
PROBE_DIR = REPO_ROOT / "musa" / "probe"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from hot_expert_table import (  # noqa: E402
    LayerCostModel,
    _evaluate_alloc_cost,
    allocate_slots_balanced,
    layer_step_cost_us,
    load_quota_plan,
    save_quota_plan,
)


def _skewed_40l_counts(E: int = 128) -> dict[int, dict[int, int]]:
    """Synthetic 40-layer workload mixing 20 concentrated layers and 20 flatter layers."""
    counts: dict[int, dict[int, int]] = {}
    for l in range(40):
        if l < 20:
            # Steep Zipf: very few hot experts dominate (>90% in top 6 slots).
            counts[l] = {e: max(1, int(10000.0 / ((e + 1) ** 2.1))) for e in range(E)}
        else:
            # Shallow Zipf: needs many more GPU slots to balance CPU cold tail.
            counts[l] = {e: max(1, int(1000.0 / ((e + 1) ** 0.55))) for e in range(E)}
    return counts


class Phase2MailboxAndPlannerTests(unittest.TestCase):
    def test_layer_step_cost_boundaries_and_equilibrium(self) -> None:
        model = LayerCostModel(
            top_k=6,
            t_gpu_base_us=40.0,
            t_gpu_per_expert_us=20.0,
            t_cpu_base_us=30.0,
            t_cpu_per_expert_us=40.0,
        )
        tg0, tc0, tm0 = layer_step_cost_us(0.0, model)
        self.assertEqual(tg0, 0.0)
        self.assertAlmostEqual(tc0, 270.0, places=6)
        self.assertAlmostEqual(tm0, 270.0, places=6)

        tg1, tc1, tm1 = layer_step_cost_us(1.0, model)
        self.assertAlmostEqual(tg1, 160.0, places=6)
        self.assertEqual(tc1, 0.0)
        self.assertAlmostEqual(tm1, 160.0, places=6)

        # Equilibrium: 40 + 120*hr == 30 + 240*(1 - hr) => hr = 23/36
        hr_eq = 23.0 / 36.0
        tge, tce, tme = layer_step_cost_us(hr_eq, model)
        self.assertAlmostEqual(tge, tce, places=6)
        self.assertAlmostEqual(tme, tge, places=6)

    def test_balanced_dp_beats_uniform_and_greedy_on_40l_skewed_workload(self) -> None:
        counts = _skewed_40l_counts(E=128)
        model = LayerCostModel()
        alloc, summary = allocate_slots_balanced(
            counts,
            40,
            640,
            cost_model=model,
            min_slots=2,
            max_slots_per_layer=40,
        )
        self.assertLess(summary["balanced"]["step_us"], summary["uniform"]["step_us"])
        self.assertLess(summary["balanced"]["step_us"], summary["greedy_freq"]["step_us"])
        self.assertLessEqual(summary["total_slots_used"], 640)
        self.assertGreater(summary["speedup_vs_uniform"], 1.0)
        self.assertGreater(summary["speedup_vs_greedy"], 1.0)
        for l in range(40):
            self.assertGreaterEqual(alloc[l], 2)
            self.assertLessEqual(alloc[l], 40)

        eval_us, eval_hr, _ = _evaluate_alloc_cost(counts, alloc, 40, model)
        self.assertAlmostEqual(eval_us, summary["balanced"]["step_us"], delta=0.02)
        self.assertAlmostEqual(eval_hr, summary["balanced"]["hit_rate"], places=5)

    def test_edge_cases_and_large_budget_coarse_step(self) -> None:
        empty_alloc, empty_summary = allocate_slots_balanced({}, 0, 0)
        self.assertEqual(empty_alloc, {})
        self.assertEqual(empty_summary["total_slots_used"], 0)

        zero_alloc, zero_summary = allocate_slots_balanced({0: {0: 10}}, 1, 0)
        self.assertEqual(zero_alloc, {0: 0})
        self.assertEqual(zero_summary["total_slots_used"], 0)

        # Large budget (> 4096 remaining) exercises coarse grid step > 1.
        counts_large = _skewed_40l_counts(E=256)
        model = LayerCostModel()
        alloc, summary = allocate_slots_balanced(
            counts_large,
            40,
            6000,
            cost_model=model,
            min_slots=4,
            max_slots_per_layer=256,
        )
        self.assertLessEqual(summary["total_slots_used"], 6000)
        self.assertLessEqual(summary["balanced"]["step_us"], summary["uniform"]["step_us"])
        for l in range(40):
            self.assertGreaterEqual(alloc[l], 4)
            self.assertLessEqual(alloc[l], len(counts_large[l]))
        eval_us, _, _ = _evaluate_alloc_cost(counts_large, alloc, 40, model)
        self.assertAlmostEqual(eval_us, summary["balanced"]["step_us"], delta=0.05)

    def test_quota_plan_json_roundtrip_and_invalid_schema(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "nested" / "plan.json"
            alloc = {0: 3, 1: 2}
            seeds = {0: [11, 22, 33, 44], 1: [5, 6]}
            save_quota_plan(str(p), alloc, seeds, meta={"note": "unit"})
            loaded = load_quota_plan(str(p))
            self.assertEqual(loaded, {0: (3, [11, 22, 33]), 1: (2, [5, 6])})

            bad_ver = Path(td) / "bad_ver.json"
            bad_ver.write_text(json.dumps({"version": 2, "layers": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_quota_plan(str(bad_ver))

            missing_layers = Path(td) / "missing_layers.json"
            missing_layers.write_text(json.dumps({"version": 1}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_quota_plan(str(missing_layers))

    def test_expert_profile_selftest_and_plan_balanced_cli(self) -> None:
        prof = str(PROBE_DIR / "expert_profile.py")
        res_self = subprocess.run(
            [sys.executable, prof, "--selftest"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_self.returncode, 0, msg=res_self.stdout + res_self.stderr)
        self.assertIn("ALL PASS", res_self.stdout)

        with tempfile.TemporaryDirectory() as td:
            dump_path = Path(td) / "synthetic.rdump"
            plan_path = Path(td) / "plan.json"
            # Write 8-layer skewed XTU-RDUMP binary stream (<QIIQ header + qlen*k int32).
            ts = 100
            with open(dump_path, "wb") as f:
                for step in range(40):
                    for layer_idx in range(8):
                        tag = 0x1000 + layer_idx
                        if layer_idx < 4:
                            ids = [0, 1, 2, 3, 4, 5] if step % 5 != 0 else [0, 1, 2, 10 + (step % 4), 11, 12]
                        else:
                            base = (step * 3) % 24
                            ids = [(base + k) % 24 for k in range(6)]
                        ts += 1
                        f.write(struct.pack("<QIIQ", tag, 1, 6, ts))
                        f.write(struct.pack("<6i", *ids))

            res_cli = subprocess.run(
                [
                    sys.executable,
                    prof,
                    str(dump_path),
                    "--layers",
                    "8",
                    "--budget",
                    "32",
                    "--min-slots",
                    "1",
                    "--plan-balanced",
                    str(plan_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_cli.returncode, 0, msg=res_cli.stdout + res_cli.stderr)
            self.assertIn("[balanced planner]", res_cli.stdout)
            plan = load_quota_plan(str(plan_path))
            self.assertEqual(len(plan), 8)
            self.assertLessEqual(sum(slots for slots, _ in plan.values()), 32)
            for _, (slots, seed) in plan.items():
                self.assertEqual(len(seed), slots)

    def test_py_compile_and_default_opt_in_guards(self) -> None:
        files = [
            TOOLS_DIR / "hot_expert_table.py",
            TOOLS_DIR / "hot_expert_pool.py",
            TOOLS_DIR / "musa_moe_mailbox.py",
            TOOLS_DIR / "qfnmx_cpu_moe.py",
            PROBE_DIR / "expert_profile.py",
            PROBE_DIR / "bench_musa_mailbox.py",
            PROBE_DIR / "bench_ds41f_p2_e2e.py",
        ]
        for fp in files:
            py_compile.compile(str(fp), doraise=True)

        qfnmx_src = (TOOLS_DIR / "qfnmx_cpu_moe.py").read_text(encoding="utf-8")
        self.assertNotIn("DECODE_MAILBOX", qfnmx_src)
        env_keys = set(re.findall(r'os\.environ\.get\(\s*["\']([^"\']+)["\']', qfnmx_src))
        self.assertEqual(
            env_keys,
            {
                "XTS_CPU_MOE_THREADS",
                "XTS_PIN_WEIGHTS_GB",
                "XTS_HOT_EXPERTS_TABLE",
                "XTS_HOT_EXPERTS_BUDGET",
                "XTS_HOT_EXPERTS_PER_LAYER",
            },
        )
        self.assertIn('os.environ.get("XTS_HOT_EXPERTS_TABLE", "")', qfnmx_src)
        self.assertIn("def arm_cpu_engine() -> None:", qfnmx_src)

        pool_src = (TOOLS_DIR / "hot_expert_pool.py").read_text(encoding="utf-8")
        self.assertIn("do_d2h: bool = True", pool_src)


if __name__ == "__main__":
    unittest.main()
