"""CPU unit tests for Phase 1 XTier-inspired optimizations and drop-cache default."""
from __future__ import annotations

import importlib.util
import py_compile
import subprocess
import sys
import types
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_model_fields_stub(root: Path) -> Path:
    p = root / "srt" / "arg_groups" / "fields"
    p.mkdir(parents=True)
    f = p / "model.py"
    f.write_text(
        '"""Stub fields/model.py."""\n'
        "from __future__ import annotations\n"
        "\n"
        "import msgspec\n"
        "\n"
        "class ModelArgs:\n"
        "    weight_loader_drop_cache_after_load: A[\n"
        '        bool, "Call posix_fadvise(DONTNEED) on each safetensors shard after loading it."\n'
        "    ] = False\n",
        encoding="utf-8",
    )
    return f


def test_patch_drop_cache_default_apply_check_and_cli(tmp_path: Path) -> None:
    patcher_path = REPO_ROOT / "common" / "patches" / "patch_drop_cache_default.py"
    mod = _load_mod("patch_drop_cache_default", patcher_path)

    # Empty tree with allow_missing_target skips cleanly
    assert mod.apply_or_check(tmp_path, check_only=True, allow_missing_target=True) == 0

    target = _write_model_fields_stub(tmp_path)
    orig = target.read_text(encoding="utf-8")

    assert mod.apply_or_check(tmp_path, check_only=True) == 1
    assert mod.apply_or_check(tmp_path, check_only=False) == 0

    bak = target.with_name("model.py.bak_pre_drop_cache")
    assert bak.read_text(encoding="utf-8") == orig

    updated = target.read_text(encoding="utf-8")
    assert "import argparse\n" in updated
    assert "action=argparse.BooleanOptionalAction" in updated
    assert "] = True\n" in updated
    py_compile.compile(str(target), doraise=True)
    assert mod.apply_or_check(tmp_path, check_only=True) == 0

    # Subprocess CLI verification on a second fresh dir
    cli_dir = tmp_path / "cli"
    _write_model_fields_stub(cli_dir)
    r1 = subprocess.run(
        [sys.executable, str(patcher_path), "--sglang-root", str(cli_dir), "--check"],
        capture_output=True,
        text=True,
    )
    assert r1.returncode == 1
    r2 = subprocess.run(
        [sys.executable, str(patcher_path), "--sglang-root", str(cli_dir)],
        capture_output=True,
        text=True,
    )
    assert r2.returncode == 0, r2.stderr
    r3 = subprocess.run(
        [sys.executable, str(patcher_path), "--sglang-root", str(cli_dir), "--check"],
        capture_output=True,
        text=True,
    )
    assert r3.returncode == 0, r3.stderr


def test_maybe_truncate_compact_layout_bs1_and_bs2(monkeypatch) -> None:
    da = _load_mod("dspark_adaptive", REPO_ROOT / "cuda" / "a100" / "dspark_adaptive.py")
    da.reset_truncate_log_state()

    class _FakeLayout:
        def __init__(self, verify_lens: torch.Tensor, graph_num_tokens: int) -> None:
            self.verify_lens = verify_lens
            self.graph_num_tokens = graph_num_tokens

        @classmethod
        def from_verify_lens_device(cls, *, verify_lens: torch.Tensor, graph_num_tokens: int):
            return cls(verify_lens=verify_lens, graph_num_tokens=graph_num_tokens)

    synced = []

    class _FakeTpSync:
        def sync(self, site, tensor):
            synced.append((site, tensor.clone()))

    fake_tp_mod = types.SimpleNamespace(
        SpecTpSyncSite=types.SimpleNamespace(DSPARK_PLAN="DSPARK_PLAN")
    )
    monkeypatch.setitem(sys.modules, "sglang", types.ModuleType("sglang"))
    monkeypatch.setitem(sys.modules, "sglang.srt", types.ModuleType("sglang.srt"))
    monkeypatch.setitem(
        sys.modules, "sglang.srt.speculative", types.ModuleType("sglang.srt.speculative")
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.speculative.spec_tp_sync", fake_tp_mod)

    monkeypatch.setenv("XTS_DSPARK_TRUNCATE", "0.25")
    # bs=1: cumprod([0.9, 0.8, 0.25, 0.1, 0.1]) = [0.9, 0.72, 0.18, ...] -> keep=2 -> cap=3
    l1 = _FakeLayout(torch.tensor([6], dtype=torch.int32), graph_num_tokens=6)
    c1 = torch.tensor([[0.9, 0.8, 0.25, 0.1, 0.1]], dtype=torch.float32)
    out1 = da.maybe_truncate_compact_layout(
        l1, c1, verify_num_draft_tokens=6, tp_sync=_FakeTpSync()
    )
    assert out1.verify_lens.tolist() == [3]
    assert out1.graph_num_tokens == 6
    assert len(synced) == 1 and synced[0][1].tolist() == [3]

    # bs=2 with bucket cap 4: req0 capped to 4, req1 drops to 2
    l2 = _FakeLayout(torch.tensor([4, 4], dtype=torch.int32), graph_num_tokens=12)
    c2 = torch.tensor([[0.95] * 5, [0.1] * 5], dtype=torch.float32)
    out2 = da.maybe_truncate_compact_layout(l2, c2, verify_num_draft_tokens=6)
    assert out2.verify_lens.tolist() == [4, 2]
    assert out2.graph_num_tokens == 12

    # bypass_draft=True and XTS_DSPARK_TRUNCATE=0 return layout object unchanged
    assert da.maybe_truncate_compact_layout(
        l2, c2, verify_num_draft_tokens=6, bypass_draft=True
    ) is l2
    monkeypatch.setenv("XTS_DSPARK_TRUNCATE", "0")
    assert da.maybe_truncate_compact_layout(l2, c2, verify_num_draft_tokens=6) is l2


def test_active_token_flags_mask_and_reset() -> None:
    chm = _load_mod("cuda_hybrid_moe", REPO_ROOT / "cuda" / "a100" / "cuda_hybrid_moe.py")
    flags = chm.get_active_token_flags(torch.device("cpu"))
    assert flags.shape == (256,)
    assert flags.dtype == torch.bool
    assert bool(flags.all())

    masked = chm.mask_active_token_flags(torch.tensor(3, dtype=torch.int64), 6)
    assert masked is flags
    assert masked[:6].tolist() == [True, True, True, False, False, False]
    assert bool(masked[6].item()) is True

    chm.reset_active_token_flags(masked, 6)
    assert bool(masked.all()) is True
    assert chm.mask_active_token_flags(torch.tensor(3), 257) is None


def test_pav_isotonic_nondecreasing() -> None:
    prof = _load_mod("sps_profile_a100", REPO_ROOT / "cuda" / "a100" / "sps_profile_a100.py")
    fixed = prof._isotonic_nondecreasing({1: 0.0, 2: -0.002, 3: 0.005})
    assert fixed[1] == 0.0
    assert fixed[2] == 0.0
    assert abs(fixed[3] - 0.006) < 1e-12

    pooled = prof._isotonic_nondecreasing({2: 0.004, 3: 0.002, 4: 0.005})
    assert abs(pooled[2] - 0.003) < 1e-12
    assert abs(pooled[3] - 0.003) < 1e-12
    assert abs(pooled[4] - 0.005) < 1e-12

    mono = {1: 0.0, 2: 0.005, 4: 0.015}
    assert prof._isotonic_nondecreasing(mono) == mono
