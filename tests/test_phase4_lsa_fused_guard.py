#!/usr/bin/env python3
"""CPU-portable unit tests for Route A Phase 4 Regime-A fused LSA + mHC guardrails."""

from __future__ import annotations

import os
from pathlib import Path
import py_compile
import sys
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "musa" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from qfnmx_lsa_fused import (  # noqa: E402
    FUSED_ALIGN_IN_OUT_AR,
    FUSED_ALIGN_VEC16,
    FUSED_FLAG_SEQ_FENCED,
    FUSED_FLAG_SPLIT_FENCED,
    FUSED_FLAG_SPLIT_NOFENCE,
    FUSED_HC,
    FUSED_HS,
    FUSED_LSA_HC_ENV,
    can_use_fused_lsa_hc_meta,
    fused_lsa_hc_enabled,
)


class TestPhase4LsaFusedGuard(unittest.TestCase):
    def test_env_default_disabled(self) -> None:
        clean_env = {k: v for k, v in os.environ.items() if k != FUSED_LSA_HC_ENV}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            self.assertFalse(fused_lsa_hc_enabled())
            ok, reason = can_use_fused_lsa_hc_meta(
                m=1,
                hs=FUSED_HS,
                hc=FUSED_HC,
                in_ptr=4096,
                x_norm_ptr=4096,
                w_inj_ptr=8192,
                residual_ptr=12288,
                out_ptr=16384,
            )
            self.assertFalse(ok)
            self.assertEqual(reason, "env_disabled")

        with mock.patch.dict(os.environ, {FUSED_LSA_HC_ENV: "1"}, clear=False):
            self.assertTrue(fused_lsa_hc_enabled())

    def test_meta_accepts_regime_a_and_rejects_invalid(self) -> None:
        base = dict(
            hs=FUSED_HS,
            hc=FUSED_HC,
            in_ptr=0x100000,
            x_norm_ptr=0x200010,
            w_inj_ptr=0x300020,
            residual_ptr=0x400030,
            out_ptr=0x500040,
            env_enabled=True,
        )
        for m in (1, 2):
            for flg in (FUSED_FLAG_SPLIT_FENCED, FUSED_FLAG_SEQ_FENCED, FUSED_FLAG_SPLIT_NOFENCE):
                ok, reason = can_use_fused_lsa_hc_meta(m=m, flags=flg, **base)
                self.assertTrue(ok, (m, flg, reason))
                ok3, r3 = can_use_fused_lsa_hc_meta(
                    m=m,
                    flags=flg,
                    out_ar_ptr=0x600100,
                    w_norm_ptr=0x700010,
                    out_normed_ptr=0x800010,
                    **base,
                )
                self.assertTrue(ok3, (m, flg, r3))

        # Regime A M bounds
        for bad_m in (-1, 0, 3, 4, 8):
            ok, reason = can_use_fused_lsa_hc_meta(m=bad_m, **base)
            self.assertFalse(ok)
            self.assertEqual(reason, f"regime_m:{bad_m}")

        # Shape / flags / dtype / contiguity
        self.assertFalse(can_use_fused_lsa_hc_meta(m=1, hs=2048, hc=4, in_ptr=4096, x_norm_ptr=4096, w_inj_ptr=4096, residual_ptr=4096, out_ptr=4096, env_enabled=True)[0])
        self.assertFalse(can_use_fused_lsa_hc_meta(m=1, hs=2560, hc=2, in_ptr=4096, x_norm_ptr=4096, w_inj_ptr=4096, residual_ptr=4096, out_ptr=4096, env_enabled=True)[0])
        self.assertFalse(can_use_fused_lsa_hc_meta(m=1, flags=3, **base)[0])
        self.assertFalse(can_use_fused_lsa_hc_meta(m=1, dtype_name="float16", **base)[0])
        self.assertFalse(can_use_fused_lsa_hc_meta(m=1, contiguous=False, **base)[0])

        # Alignment checks
        self.assertEqual(FUSED_ALIGN_IN_OUT_AR, 256)
        self.assertEqual(FUSED_ALIGN_VEC16, 16)
        for bad_off in (16, 128):
            bad_in = dict(base, in_ptr=0x100000 + bad_off)
            ok, reason = can_use_fused_lsa_hc_meta(m=1, **bad_in)
            self.assertFalse(ok)
            self.assertEqual(reason, "align256:in_ptr")

            ok_ar, r_ar = can_use_fused_lsa_hc_meta(m=1, out_ar_ptr=0x600000 + bad_off, **base)
            self.assertFalse(ok_ar)
            self.assertEqual(r_ar, "align256:out_ar_ptr")

        for ptr_key in ("x_norm_ptr", "w_inj_ptr", "residual_ptr", "out_ptr"):
            bad = dict(base, **{ptr_key: base[ptr_key] + 4})
            ok, reason = can_use_fused_lsa_hc_meta(m=1, **bad)
            self.assertFalse(ok)
            self.assertEqual(reason, "align16:tensor")

        # Norm pointers must come as 16B-aligned pair
        self.assertEqual(
            can_use_fused_lsa_hc_meta(m=1, w_norm_ptr=0x700000, **base),
            (False, "norm_ptr_pair"),
        )
        self.assertEqual(
            can_use_fused_lsa_hc_meta(m=1, out_normed_ptr=0x800000, **base),
            (False, "norm_ptr_pair"),
        )
        self.assertEqual(
            can_use_fused_lsa_hc_meta(m=1, w_norm_ptr=0x700004, out_normed_ptr=0x800000, **base),
            (False, "align16:norm"),
        )

    def test_mu_source_invariants(self) -> None:
        src = (REPO_ROOT / "musa" / "probe" / "qfnmx_lsa_ar.mu").read_text(encoding="utf-8")
        for token in (
            "GRID_F1 = 1",
            "GRID_F2 = 2",
            "bar_base_f1",
            "bar_base_f2",
            "__threadfence_system()",
            "if (M < 1 || M > 2 || hs != FUSED_HS || hc != FUSED_HC || flags < 0 || flags > 2) return -2;",
            "if ((in_ptr & 255u) != 0) return -2;",
            "qfnmx_lsa_fused_hc_max_m",
            "qfnmx_lsa_allreduce_hc_combine_bf16",
            "qfnmx_lsa_allreduce_hc_combine_norm_bf16",
        ):
            self.assertIn(token, src)

    def test_py_compile(self) -> None:
        for rel in ("musa/tools/qfnmx_lsa_fused.py", "musa/probe/bench_lsa_hc_fused_mp.py"):
            py_compile.compile(str(REPO_ROOT / rel), doraise=True)


if __name__ == "__main__":
    unittest.main()
