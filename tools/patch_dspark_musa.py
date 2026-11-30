#!/usr/bin/env python3
"""Idempotent source patches required to run DSPARK speculative decoding on MUSA.

Runs *inside* container ``sgl52run`` (``/h/sglang-qsa/python/sglang`` is the
SGLang fork; it is not a git checkout, hence a patch script instead of a diff).

Each patch is anchored on a small literal snippet, applied at most once, and
creates a ``<file>.bak_dspark_musa`` backup on first application.

Usage::

    python3 patch_dspark_musa.py [--check]

``--check`` only reports which patches are pending (exit 0 = all applied).
"""

from __future__ import annotations

import argparse
import difflib
import pathlib
import shutil
import sys

SGL = pathlib.Path("/h/sglang-qsa/python/sglang")

PATCHES = [
    ('srt/arg_groups/speculative_hook.py', 'if not cfg.device.startswith(("cuda", "npu", "xpu")):', 'if not cfg.device.startswith(("cuda", "npu", "xpu", "musa")):'),
    ('srt/models/deepseek_v4.py', 'from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (\n    get_tc_piecewise_forward_context,\n)', 'from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (\n    get_tc_piecewise_forward_context,\n    set_tc_piecewise_forward_context,\n)'),
    ('srt/models/deepseek_v4.py', 'class DeepseekV4ForCausalLM(nn.Module):', '\n_XTS_LAYERS = None\n\n\ndef _xts_piecewise_context_if_absent(layer_model, forward_batch):\n    """Publish the tc_piecewise context the model\'s eager graph breaks read.\n\n    The normal decode path enters ``DSparkV4ReplayTail._break_context``, which\n    installs ``set_tc_piecewise_forward_context``. DSPARK target-verify capture\n    and replay call the model directly, so those breaks would dereference\n    ``None``; installing the equivalent context here covers capture, replay\n    and eager execution alike.\n    """\n    global _XTS_LAYERS\n    if get_tc_piecewise_forward_context() is not None:\n        return nullcontext()\n    if _XTS_LAYERS is None:\n        from sglang.srt.model_executor.model_runner_components.layer_setup import (\n            compute_attention_and_moe_layers,\n        )\n\n        _XTS_LAYERS = compute_attention_and_moe_layers(layer_model)\n    layers = _XTS_LAYERS\n    return set_tc_piecewise_forward_context(\n        forward_batch,\n        layers.attention_layers,\n        None,\n        layers.moe_layers,\n        layers.moe_fusions,\n        dsa_indexers=layers.dsa_indexers,\n        mha_companion_layers=layers.mha_companion_layers,\n    )\n\n\nclass DeepseekV4ForCausalLM(nn.Module):'),
    ('srt/models/deepseek_v4.py', '        with get_attn_tp_context().maybe_input_scattered(forward_batch):\n            hidden_states = self.model.forward(\n                input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors\n            )', '        with get_attn_tp_context().maybe_input_scattered(forward_batch):\n            with _xts_piecewise_context_if_absent(self.model, forward_batch):\n                hidden_states = self.model.forward(\n                    input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors\n                )'),
]


def patch_one(rel: str, old: str, new: str, check_only: bool, mode: str = "one") -> str:
    path = SGL / rel
    text = path.read_text()
    if new in text:
        return f"[skip] {rel}: already patched"
    hits = text.count(old)
    if hits == 0 or (mode == "one" and hits != 1):
        return f"[FAIL] {rel}: anchor found {hits} times"
    if check_only:
        return f"[todo] {rel}: patch pending ({hits} sites)"
    shutil.copyfile(path, str(path) + ".bak_dspark_musa")
    path.write_text(text.replace(old, new))
    diff = "".join(
        difflib.unified_diff(
            text.splitlines(True),
            (text.replace(old, new)).splitlines(True),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
            n=2,
        )
    )
    return f"[done] {rel}\n{diff}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    failed = 0
    for patch in PATCHES:
        rel, old, new = patch[0], patch[1], patch[2]
        mode = patch[3] if len(patch) > 3 else "one"
        msg = patch_one(rel, old, new, args.check, mode)
        print(msg)
        failed += msg.startswith("[FAIL]")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
