#!/usr/bin/env python3
"""Offline unit tests for SM120 NVFP4 whole-layer hybrid MoE & patchers."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None

SM120_DIR = Path(__file__).resolve().parent
if str(SM120_DIR) not in sys.path:
    sys.path.insert(0, str(SM120_DIR))

from cuda_hybrid_nvfp4_moe import (  # noqa: E402
    fold_nvfp4_gate_up_scales_for_cpu,
    is_layer_cpu_offloaded,
    parse_resident_layers,
    plan_vram_budget,
)
from patch_sglang_sm120_hybrid import (  # noqa: E402
    PATCHES as SGLANG_PATCHES,
    run_patcher as run_sglang_patcher,
)
from patch_xiaotu_moe_nvfp4_gk16 import (  # noqa: E402
    PATCHES as MOE_PATCHES,
    run_patcher as run_moe_patcher,
)


class _DummyNvfp4Method:
    pass


ModelOptNvFp4FusedMoEMethod = type("ModelOptNvFp4FusedMoEMethod", (), {})
Fp8MoEMethod = type("Fp8MoEMethod", (), {})


class TestWholeLayerHybridPolicy(unittest.TestCase):
    def test_parse_resident_layers(self):
        self.assertEqual(parse_resident_layers("0"), set())
        self.assertEqual(parse_resident_layers("none"), set())
        self.assertEqual(parse_resident_layers("all", num_layers=48), set(range(48)))
        self.assertEqual(parse_resident_layers("32", num_layers=48), set(range(32)))
        self.assertEqual(
            parse_resident_layers("0-2,10,46-47", num_layers=48),
            {0, 1, 2, 10, 46, 47},
        )
        self.assertEqual(
            parse_resident_layers("auto", num_layers=48, default_auto_count=24),
            set(range(24)),
        )
        with self.assertRaises(ValueError):
            parse_resident_layers("10-5", num_layers=48)

    def test_plan_vram_budget_4x256k(self):
        bf16 = plan_vram_budget(vram_gib=95.5, kv_mode="bf16", enable_mtp=True)
        self.assertTrue(bf16["fits_kv_target"])
        self.assertEqual(bf16["kv_tokens"], 1048576)
        self.assertGreaterEqual(bf16["max_resident_layers"], 34)
        self.assertLess(bf16["max_resident_layers"], 48)
        self.assertGreaterEqual(bf16["recommended_resident_layers"], 30)
        self.assertEqual(
            bf16["recommended_resident_layers"] + bf16["cpu_offload_layers"], 48
        )

        fp8 = plan_vram_budget(vram_gib=95.5, kv_mode="fp8_e4m3", enable_mtp=True)
        self.assertTrue(fp8["fits_kv_target"])
        self.assertGreater(fp8["max_resident_layers"], bf16["max_resident_layers"])
        self.assertGreaterEqual(fp8["recommended_resident_layers"], 40)

        tiny = plan_vram_budget(vram_gib=24.0, kv_mode="bf16", enable_mtp=True)
        self.assertFalse(tiny["fits_kv_target"])

    def test_is_layer_cpu_offloaded_respects_mtp_and_resident(self):
        old_env = os.environ.copy()
        try:
            os.environ["XTS_CPU_EXPERTS"] = "1"
            os.environ["XTS_GPU_RESIDENT_LAYERS"] = "0-31"
            nvfp4_qm = ModelOptNvFp4FusedMoEMethod()
            fp8_qm = Fp8MoEMethod()

            # Resident GPU layers keep native GPU execution
            self.assertFalse(
                is_layer_cpu_offloaded(0, "model.language_model.layers.0.mlp.experts", nvfp4_qm)
            )
            self.assertFalse(
                is_layer_cpu_offloaded(31, "model.language_model.layers.31.mlp.experts", nvfp4_qm)
            )
            # Non-resident NVFP4 layers go to CPU hybrid
            self.assertTrue(
                is_layer_cpu_offloaded(32, "model.language_model.layers.32.mlp.experts", nvfp4_qm)
            )
            self.assertTrue(
                is_layer_cpu_offloaded(47, "model.language_model.layers.47.mlp.experts", nvfp4_qm)
            )
            # MTP layer is NEVER offloaded
            self.assertFalse(
                is_layer_cpu_offloaded(0, "mtp.layers.0.mlp.experts", fp8_qm)
            )
            self.assertFalse(
                is_layer_cpu_offloaded(0, "mtp.layers.0.mlp.experts", nvfp4_qm)
            )
            # Disabled globally
            os.environ["XTS_CPU_EXPERTS"] = "0"
            self.assertFalse(
                is_layer_cpu_offloaded(32, "model.language_model.layers.32.mlp.experts", nvfp4_qm)
            )
        finally:
            os.environ.clear()
            os.environ.update(old_env)

    def test_notebook_json_and_no_hot_pool(self):
        nb_path = SM120_DIR / "colab_rtx6000_qwen38_nvfp4.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 7)
        hybrid_code = (SM120_DIR / "cuda_hybrid_nvfp4_moe.py").read_text(encoding="utf-8")
        self.assertNotIn("hot_expert_pool", hybrid_code.lower())
        self.assertNotIn("XTS_HOT_EXPERTS_BUDGET", hybrid_code)

    @unittest.skipIf(np is None, "numpy not installed in this python")
    def test_fold_nvfp4_gate_up_scales_parity(self):
        rng = np.random.default_rng(42)
        E, I, G = 4, 8, 10
        s13 = rng.uniform(0.1, 2.0, size=(E, 2 * I, G)).astype(np.float32)
        gs13 = rng.uniform(0.5, 3.0, size=(E, 2)).astype(np.float32)
        folded, ones = fold_nvfp4_gate_up_scales_for_cpu(s13, gs13)
        np.testing.assert_allclose(ones, np.ones((E,), dtype=np.float32))
        ref_gate = s13[:, :I, :] * gs13[:, 0].reshape(E, 1, 1)
        ref_up = s13[:, I:, :] * gs13[:, 1].reshape(E, 1, 1)
        np.testing.assert_allclose(folded[:, :I, :], ref_gate, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(folded[:, I:, :], ref_up, rtol=1e-6, atol=1e-6)


class TestPatchersIdempotency(unittest.TestCase):
    def test_sglang_patcher_on_temp_copy(self):
        qsa_root = Path("/root/lvllm/repos/sglang-qsa/python/sglang")
        if not qsa_root.exists():
            self.skipTest("local sglang-qsa mirror not present")
        with tempfile.TemporaryDirectory(prefix="test_sglang_patch_") as tmp:
            dst_root = Path(tmp) / "sglang"
            for rel in sorted({p.rel_path for p in SGLANG_PATCHES}):
                src = qsa_root / rel
                dst = dst_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            # Pending before apply
            self.assertNotEqual(run_sglang_patcher(dst_root, check_only=True), 0)
            # Apply cleanly
            self.assertEqual(run_sglang_patcher(dst_root, check_only=False), 0)
            # Re-check must report 0 failures (100% idempotent)
            self.assertEqual(run_sglang_patcher(dst_root, check_only=True), 0)
            # Compile every patched Python file + runtime module
            py_files = [str(dst_root / "srt/layers/moe/cuda_hybrid_nvfp4_moe.py")] + [
                str(dst_root / rel) for rel in sorted({p.rel_path for p in SGLANG_PATCHES})
            ]
            subprocess.run(
                [sys.executable, "-m", "py_compile", *py_files],
                check=True,
            )

    def test_xiaotu_moe_gk16_patcher_on_temp_copy(self):
        csrc_root = Path("/root/lvllm/repos/xiaotu-llm/xiaotu_moe/csrc")
        if not csrc_root.exists():
            self.skipTest("local xiaotu-llm mirror not present")
        with tempfile.TemporaryDirectory(prefix="test_xmoe_gk16_") as tmp:
            dst_csrc = Path(tmp) / "csrc"
            shutil.copytree(csrc_root / "moe", dst_csrc / "moe")
            self.assertNotEqual(run_moe_patcher(dst_csrc, check_only=True), 0)
            self.assertEqual(run_moe_patcher(dst_csrc, check_only=False), 0)
            self.assertEqual(run_moe_patcher(dst_csrc, check_only=True), 0)


if __name__ == "__main__":
    unittest.main()
