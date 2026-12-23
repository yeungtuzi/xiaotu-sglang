"""CPU unit tests for the DS41F output-side rank-2 edit patcher and helper."""
from __future__ import annotations

import importlib.util
import py_compile
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCHER_PATH = REPO_ROOT / "common" / "patches" / "patch_dsv41_output_edit.py"


def _load_patcher():
    spec = importlib.util.spec_from_file_location("patch_dsv41_output_edit", PATCHER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_fresh_sources(root: Path) -> None:
    m = root / "srt" / "models"
    m.mkdir(parents=True)
    (m / "deepseek_v4.py").write_text(
        "class DeepseekV4ForCausalLM(nn.Module):\n"
        "    supports_cuda_vmm_feature_transport = True\n"
        "\n"
        "    def forward_mqa(self, o, mhc=None):\n"
        "        o, _ = self.wo_b(\n"
        "            o if isinstance(o, Mxfp8SwizzledInput) else o.flatten(1),\n"
        "            skip_all_reduce=mhc is not None,\n"
        "        )\n"
        "        if mhc is not None:\n"
        "            o = mhc.combine(o)\n"
        "        if self.attn_tp_size > 1 and self.attn_tp_size < get_parallel().tp_size:\n"
        "            o = attn_tp_all_reduce(o)\n"
        "\n"
        "        return o\n"
        "\n"
        "    def load(self, is_nextn=False, weight_names=None):\n"
        "        self.post_load_weights(is_nextn=is_nextn, weight_names=weight_names)\n"
        "        if not is_nextn:\n"
        "            self._prewarm_mhc_kernels()\n",
        encoding="utf-8",
    )
    (m / "deepseek_v2.py").write_text(
        "class DeepseekV2MLP(nn.Module):\n"
        "    def forward(self, x):\n"
        "        if getattr(self, '_nvfp4', False):\n"
        "            out, _ = self.down_proj((out_fp4, out_scale))\n"
        "            return out\n"
        "        if getattr(self, '_dg', False):\n"
        "            deep_gemm_wrapper.gemm_nt_f8f8bf16(\n"
        "                (down_input_fp8, down_input_scale),\n"
        "                (self.down_proj.weight, self.down_proj.weight_scale_inv),\n"
        "                down_output,\n"
        "            )\n"
        "            return down_output\n"
        "        x, _ = self.down_proj(x)\n"
        "        return x\n"
        "\n"
        "\n"
        "class MoEGate(nn.Module):\n"
        "    pass\n",
        encoding="utf-8",
    )


def _write_v1_sources(root: Path) -> None:
    m = root / "srt" / "models"
    m.mkdir(parents=True)
    (m / "deepseek_v4.py").write_text(
        "def _xts_dsv41_output_edit(x, b, neg_sbt):\n"
        "    return x\n"
        "\n"
        "def _xts_dsv41_output_edit_load(model, edit_path=None):\n"
        "    return 0\n"
        "\n"
        "class DeepseekV4ForCausalLM(nn.Module):\n"
        "    supports_cuda_vmm_feature_transport = True\n"
        "\n"
        "    def forward_mqa(self, o, mhc=None):\n"
        "        o, _ = self.wo_b(\n"
        "            o if isinstance(o, Mxfp8SwizzledInput) else o.flatten(1),\n"
        "            skip_all_reduce=mhc is not None,\n"
        "        )\n"
        "        if mhc is not None:\n"
        "            o = mhc.combine(o)\n"
        "        if self.attn_tp_size > 1 and self.attn_tp_size < get_parallel().tp_size:\n"
        "            o = attn_tp_all_reduce(o)\n"
        '        if getattr(self, "_xts_oe_b", None) is not None:\n'
        "            o = _xts_dsv41_output_edit(o, self._xts_oe_b, self._xts_oe_neg_sbt)\n"
        "\n"
        "        return o\n"
        "\n"
        "    def load(self, is_nextn=False, weight_names=None):\n"
        "        self.post_load_weights(is_nextn=is_nextn, weight_names=weight_names)\n"
        "        if not is_nextn:\n"
        "            self._prewarm_mhc_kernels()\n"
        "            _xts_dsv41_output_edit_load(self)\n",
        encoding="utf-8",
    )
    (m / "deepseek_v2.py").write_text(
        "class DeepseekV2MLP(nn.Module):\n"
        "    def forward(self, x):\n"
        "        if getattr(self, '_dg', False):\n"
        "            deep_gemm_wrapper.gemm_nt_f8f8bf16(\n"
        "                (down_input_fp8, down_input_scale),\n"
        "                (self.down_proj.weight, self.down_proj.weight_scale_inv),\n"
        "                down_output,\n"
        "            )\n"
        "            return down_output\n"
        "        x, _ = self.down_proj(x)\n"
        '        if getattr(self, "_xts_oe_b", None) is not None:\n'
        "            import sys as _xts_sys\n"
        '            _xts_mod = _xts_sys.modules.get("sglang.srt.models.deepseek_v4")\n'
        '            if _xts_mod is not None and hasattr(_xts_mod, "_xts_dsv41_output_edit"):\n'
        "                x = _xts_mod._xts_dsv41_output_edit(x, self._xts_oe_b, self._xts_oe_neg_sbt)\n"
        "        return x\n"
        "\n"
        "\n"
        "class MoEGate(nn.Module):\n"
        "    pass\n",
        encoding="utf-8",
    )


def _extract_helpers(v4_src: str) -> dict[str, object]:
    start = v4_src.index("def _xts_dsv41_output_edit(")
    end = v4_src.index("class DeepseekV4ForCausalLM")
    ns: dict[str, object] = {
        "torch": torch,
        "Optional": object,
        "nn": types.SimpleNamespace(Module=torch.nn.Module),
        "logger": types.SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None),
    }
    exec(v4_src[start:end], ns)
    return ns


def test_patch_apply_and_check_idempotent(tmp_path: Path) -> None:
    patcher = _load_patcher()
    _write_fresh_sources(tmp_path)
    v4_path = tmp_path / "srt/models/deepseek_v4.py"
    v2_path = tmp_path / "srt/models/deepseek_v2.py"
    orig_v4 = v4_path.read_text(encoding="utf-8")
    orig_v2 = v2_path.read_text(encoding="utf-8")

    assert patcher.apply_or_check(tmp_path, check_only=True) == 1
    assert patcher.apply_or_check(tmp_path, check_only=False) == 0

    v4_bak = v4_path.with_name("deepseek_v4.py.bak_pre_output_edit")
    v2_bak = v2_path.with_name("deepseek_v2.py.bak_pre_output_edit")
    assert v4_bak.read_text(encoding="utf-8") == orig_v4
    assert v2_bak.read_text(encoding="utf-8") == orig_v2

    v4 = v4_path.read_text(encoding="utf-8")
    v2 = v2_path.read_text(encoding="utf-8")
    assert "# XTS_DSV41_OUTPUT_EDIT_V2" in v4
    assert "# XTS_DSV41_OUTPUT_EDIT_WO_B_V2" in v4
    assert v4.index("# XTS_DSV41_OUTPUT_EDIT_WO_B_V2") < v4.index("if mhc is not None:")
    assert "_xts_dsv41_output_edit_load(self)" in v4

    assert "def _xts_apply_output_edit(self, x: torch.Tensor)" in v2
    assert "return self._xts_apply_output_edit(out)" in v2
    assert "return self._xts_apply_output_edit(down_output)" in v2
    assert "return self._xts_apply_output_edit(x)" in v2
    assert "import sys as _xts_sys" not in v2

    py_compile.compile(str(v4_path), doraise=True)
    py_compile.compile(str(v2_path), doraise=True)
    assert patcher.apply_or_check(tmp_path, check_only=True) == 0
    assert patcher.apply_or_check(tmp_path, check_only=False) == 0
    assert v4_bak.read_text(encoding="utf-8") == orig_v4


def test_v1_in_place_upgrade_removes_duplicate_hooks(tmp_path: Path) -> None:
    patcher = _load_patcher()
    _write_v1_sources(tmp_path)
    v4_path = tmp_path / "srt/models/deepseek_v4.py"
    v2_path = tmp_path / "srt/models/deepseek_v2.py"
    v1_v4 = v4_path.read_text(encoding="utf-8")

    assert patcher.apply_or_check(tmp_path, check_only=True) == 1
    assert patcher.apply_or_check(tmp_path, check_only=False) == 0
    assert v4_path.with_name("deepseek_v4.py.bak_pre_output_edit").read_text(encoding="utf-8") == v1_v4

    v4 = v4_path.read_text(encoding="utf-8")
    v2 = v2_path.read_text(encoding="utf-8")
    assert "# XTS_DSV41_OUTPUT_EDIT_V2" in v4
    assert "# XTS_DSV41_OUTPUT_EDIT_WO_B_V2" in v4
    mqa_body = v4[v4.index("def forward_mqa("):v4.index("def load(")]
    assert mqa_body.count("_xts_dsv41_output_edit(") == 1
    assert mqa_body.index("_xts_dsv41_output_edit(") < mqa_body.index("if mhc is not None:")
    assert "def _xts_apply_output_edit(self, x: torch.Tensor)" in v2
    assert "return self._xts_apply_output_edit(down_output)" in v2
    assert "import sys as _xts_sys" not in v2

    py_compile.compile(str(v4_path), doraise=True)
    py_compile.compile(str(v2_path), doraise=True)
    assert patcher.apply_or_check(tmp_path, check_only=True) == 0


def test_cli_invocation_and_allow_missing_target(tmp_path: Path) -> None:
    r0 = subprocess.run(
        [sys.executable, str(PATCHER_PATH), "--sglang-root", str(tmp_path), "--allow-missing-target", "--check"],
        capture_output=True,
        text=True,
    )
    assert r0.returncode == 0, r0.stderr

    _write_fresh_sources(tmp_path)
    r1 = subprocess.run(
        [sys.executable, str(PATCHER_PATH), "--sglang-root", str(tmp_path), "--check"],
        capture_output=True,
        text=True,
    )
    assert r1.returncode == 1
    r2 = subprocess.run(
        [sys.executable, str(PATCHER_PATH), "--sglang-root", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert r2.returncode == 0, r2.stderr
    r3 = subprocess.run(
        [sys.executable, str(PATCHER_PATH), "--sglang-root", str(tmp_path), "--check"],
        capture_output=True,
        text=True,
    )
    assert r3.returncode == 0, r3.stderr


def test_edit_math_2d_3d_and_tp2_commutativity(tmp_path: Path) -> None:
    patcher = _load_patcher()
    _write_fresh_sources(tmp_path)
    assert patcher.apply_or_check(tmp_path, check_only=False) == 0

    ns = _extract_helpers((tmp_path / "srt/models/deepseek_v4.py").read_text(encoding="utf-8"))
    fn = ns["_xts_dsv41_output_edit"]

    v2_src = (tmp_path / "srt/models/deepseek_v2.py").read_text(encoding="utf-8")
    mlp_method = v2_src[v2_src.index("    def _xts_apply_output_edit("):v2_src.index("\nclass MoEGate(")]
    mlp_ns: dict[str, object] = {"torch": torch}
    exec("def _wrap():\n" + "\n".join("    " + line for line in mlp_method.splitlines()), mlp_ns)

    torch.manual_seed(0)
    hidden, in_dim, rank = 16, 8, 2
    w = torch.randn(hidden, in_dim)
    b, _ = torch.linalg.qr(torch.randn(hidden, rank))
    s = 1.35
    sbt = -s * b.T
    w_edit = w - s * (b @ (b.T @ w))

    # 2D (addmm path) + TP=2 partial-sum commutativity (x @ W^T = sum_r x_r @ W_r^T)
    x2 = torch.randn(5, in_dim)
    y2 = x2 @ w.T
    got2 = fn(y2.to(torch.bfloat16), b.to(torch.bfloat16), sbt.to(torch.bfloat16)).float()
    want2 = x2 @ w_edit.T
    assert torch.allclose(got2, want2, atol=2e-1, rtol=2e-2)

    y_r0 = x2[:, :4] @ w[:, :4].T
    y_r1 = x2[:, 4:] @ w[:, 4:].T
    tp2_sum = fn(y_r0, b, sbt) + fn(y_r1, b, sbt)
    assert torch.allclose(tp2_sum, want2, atol=1e-5, rtol=1e-5)

    # 3D path
    x3 = torch.randn(2, 3, in_dim)
    got3 = fn((x3 @ w.T).to(torch.bfloat16), b.to(torch.bfloat16), sbt.to(torch.bfloat16)).float()
    assert torch.allclose(got3, x3 @ w_edit.T, atol=2e-1, rtol=2e-2)

    # Verify _xts_apply_output_edit helper exists cleanly in MLP text
    mod_ns: dict[str, object] = {"torch": torch}
    exec("class _Stub:\n" + mlp_method, mod_ns)
    stub = mod_ns["_Stub"]()
    stub._xts_oe_b = b.to(torch.bfloat16)
    stub._xts_oe_neg_sbt = sbt.to(torch.bfloat16)
    got_mlp = stub._xts_apply_output_edit(y2.to(torch.bfloat16)).float()
    assert torch.allclose(got_mlp, want2, atol=2e-1, rtol=2e-2)


def test_edit_loader_buffers_dtype_pp_and_controls(tmp_path: Path, monkeypatch) -> None:
    patcher = _load_patcher()
    _write_fresh_sources(tmp_path)
    assert patcher.apply_or_check(tmp_path, check_only=False) == 0
    ns = _extract_helpers((tmp_path / "srt/models/deepseek_v4.py").read_text(encoding="utf-8"))
    loader = ns["_xts_dsv41_output_edit_load"]

    from safetensors.torch import save_file

    edit_path = tmp_path / "edit.safetensors"
    b0 = torch.randn(16, 2)
    b1 = torch.randn(16, 2)
    b2 = torch.randn(16, 2)
    save_file(
        {
            "basis.layer0": b0,
            "strength.layer0.attn.wo_b": torch.tensor([1.0]),
            "basis.layer1": b1,
            "strength.layer1.attn.wo_b": torch.tensor([1.25]),
            "strength.layer1.ffn.shared_experts.w2": torch.tensor([0.5]),
            "basis.layer2": b2,
            "strength.layer2.attn.wo_b": torch.tensor([0.75]),
        },
        str(edit_path),
    )

    class _DummyMod(torch.nn.Module):
        pass

    def _mk_layer():
        attn = _DummyMod()
        attn.wo_b = types.SimpleNamespace(weight=torch.zeros(4, 16, dtype=torch.uint8))
        se = _DummyMod()
        se.down_proj = types.SimpleNamespace(weight=torch.zeros(16, 4, dtype=torch.uint8))
        ln = types.SimpleNamespace(weight=torch.zeros(16, dtype=torch.float16))
        return types.SimpleNamespace(
            self_attn=attn,
            mlp=types.SimpleNamespace(shared_experts=se),
            input_layernorm=ln,
        )

    layers = [_mk_layer(), _mk_layer(), _mk_layer()]
    model = types.SimpleNamespace(
        config=types.SimpleNamespace(hidden_size=16, torch_dtype=None),
        model=types.SimpleNamespace(layers=layers, start_layer=1, end_layer=2),
    )

    # Disabled / unset / scale=0 controls
    monkeypatch.setenv("XTS_DS41F_OUTPUT_EDIT_PATH", str(edit_path))
    monkeypatch.setenv("XTS_DS41F_OUTPUT_EDIT_DISABLE", "1")
    assert loader(model) == 0
    monkeypatch.setenv("XTS_DS41F_OUTPUT_EDIT_DISABLE", "0")
    monkeypatch.setenv("XTS_DS41F_OUTPUT_EDIT_SCALE", "0")
    assert loader(model) == 0
    monkeypatch.setenv("XTS_DS41F_OUTPUT_EDIT_SCALE", "1.0")
    monkeypatch.delenv("XTS_DS41F_OUTPUT_EDIT_PATH", raising=False)
    assert loader(model) == 0

    # Explicit missing path must fail loudly
    monkeypatch.setenv("XTS_DS41F_OUTPUT_EDIT_PATH", str(tmp_path / "missing.safetensors"))
    with pytest.raises(FileNotFoundError):
        loader(model)

    # Actual load: PP slice only populates layer 1, infers float16, non-persistent buffers
    monkeypatch.setenv("XTS_DS41F_OUTPUT_EDIT_PATH", str(edit_path))
    assert loader(model) == 2
    assert not hasattr(layers[0].self_attn, "_xts_oe_b")
    assert not hasattr(layers[2].self_attn, "_xts_oe_b")
    attn1 = layers[1].self_attn
    se1 = layers[1].mlp.shared_experts
    assert "_xts_oe_b" in attn1._buffers
    assert "_xts_oe_b" in attn1._non_persistent_buffers_set
    assert "_xts_oe_b" not in attn1.state_dict()
    assert attn1._xts_oe_b.dtype == torch.float16
    assert se1._xts_oe_neg_sbt.dtype == torch.float16
    assert torch.allclose(attn1._xts_oe_b.float(), b1.to(torch.float16).float())
    assert torch.allclose(se1._xts_oe_neg_sbt.float(), (-0.5 * b1.T).to(torch.float16).float())
