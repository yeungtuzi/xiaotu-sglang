#!/usr/bin/env python3
"""Idempotent source patches required to run DSPARK speculative decoding on MUSA.

Runs *inside* container ``sgl52run`` (``/h/sglang-qsa/python/sglang`` is the
SGLang fork; it is not a git checkout, hence a patch script instead of a diff).

Every patch is anchored on a literal snippet, applied at most once (the
canonical replacement contains a sentinel marker), and the touched files are
backed up as ``<file>.bak_dspark_musa`` on first application.

Patches
-------
1. ``speculative_hook``: accept ``device="musa"`` for DSPARK.
2. ``deepseek_v4``: expose ``set_tc_piecewise_forward_context`` on import.
3. ``deepseek_v4``: publish that context for *target-verify* forwards only.
4. ``decode_cuda_graph_runner``: publish it again around graph *replay*, where
   the breakable graph re-executes the eager breaks (verify only).
5. ``dspark_worker_v2``: ``XTS_DSPARK_DRAFT_GRAPH=0`` skips draft graph capture.

Both context hooks are gated on ``forward_mode.is_target_verify()``, so the
normal (non-speculative) decode path is byte-for-byte unaffected.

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

MODEL = "srt/models/deepseek_v4.py"
RUNNER = "srt/model_executor/runner/decode_cuda_graph_runner.py"

VERIFY_HELPER = '''_XTS_LAYERS = None


def _xts_piecewise_context_if_absent(layer_model, forward_batch, apply=True):
    """Publish the tc_piecewise context for DSPARK target-verify. (XTS_DSPARK_MUSA_VERIFY_CTX)"""
    global _XTS_LAYERS
    if not apply or get_tc_piecewise_forward_context() is not None:
        return nullcontext()
    if _XTS_LAYERS is None:
        from sglang.srt.model_executor.model_runner_components.layer_setup import (
            compute_attention_and_moe_layers,
        )

        _XTS_LAYERS = compute_attention_and_moe_layers(layer_model)
    layers = _XTS_LAYERS
    return set_tc_piecewise_forward_context(
        forward_batch,
        layers.attention_layers,
        None,
        layers.moe_layers,
        layers.moe_fusions,
        dsa_indexers=layers.dsa_indexers,
        mha_companion_layers=layers.mha_companion_layers,
    )


'''

REPLAY_HELPER = '''_XTS_REPLAY_LAYERS = None


def _xts_replay_context_if_absent(model_runner, forward_batch, apply=True):
    """Install the tc_piecewise context for graph replay. (XTS_DSPARK_MUSA_REPLAY_CTX)"""
    from contextlib import nullcontext

    global _XTS_REPLAY_LAYERS
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
        get_tc_piecewise_forward_context,
        set_tc_piecewise_forward_context,
    )

    if not apply or get_tc_piecewise_forward_context() is not None:
        return nullcontext()
    model = getattr(getattr(model_runner, "model", None), "model", None) or getattr(
        model_runner, "model", None
    )
    if model is None:
        return nullcontext()
    if _XTS_REPLAY_LAYERS is None:
        from sglang.srt.model_executor.model_runner_components.layer_setup import (
            compute_attention_and_moe_layers,
        )

        _XTS_REPLAY_LAYERS = compute_attention_and_moe_layers(model)
    layers = _XTS_REPLAY_LAYERS
    return set_tc_piecewise_forward_context(
        forward_batch,
        layers.attention_layers,
        None,
        layers.moe_layers,
        layers.moe_fusions,
        dsa_indexers=layers.dsa_indexers,
        mha_companion_layers=layers.mha_companion_layers,
    )


'''

PATCHES = [
    (
        "srt/layers/attention/deepseek_v4_backend.py",
        "        layer_id = layer.layer_id\n"
        "        metadata = self.forward_metadata\n"
        "        core_attn_metadata = metadata.core_attn_metadata",
        "        layer_id = layer.layer_id\n"
        "        metadata = self.forward_metadata\n"
        "        # XTS_DSPARK_MUSA_VERIFY_ATTN: the eager verify break runs outside the\n"
        "        # captured segment, where init_forward_metadata_in_graph has already\n"
        "        # upgraded Raw->Full; do the same upgrade here before reading fields.\n"
        "        if type(metadata).__name__ == \"DSV4RawVerifyMetadata\":\n"
        "            metadata = self.make_forward_metadata_from_raw_verify(\n"
        "                raw_metadata=metadata,\n"
        "                online_c128_state_slot_offset=self.online_c128_mtp.state_slot_offset(),\n"
        "            )\n"
        "            self.forward_metadata = metadata\n"
        "            self.tail_forward_metadata = None\n"
        "        core_attn_metadata = metadata.core_attn_metadata",
    ),
    (
        "srt/arg_groups/speculative_hook.py",
        'if not cfg.device.startswith(("cuda", "npu", "xpu")):',
        'if not cfg.device.startswith(("cuda", "npu", "xpu", "musa")):',
    ),
    (
        MODEL,
        "from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (\n"
        "    get_tc_piecewise_forward_context,\n)",
        "from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (\n"
        "    get_tc_piecewise_forward_context,\n"
        "    set_tc_piecewise_forward_context,\n)",
    ),
    (
        MODEL,
        "class DeepseekV4ForCausalLM(nn.Module):",
        VERIFY_HELPER + "class DeepseekV4ForCausalLM(nn.Module):",
    ),
    (
        MODEL,
        "            with _xts_piecewise_context_if_absent(self.model, forward_batch):",
        "            with _xts_piecewise_context_if_absent(\n"
        "                self.model,\n"
        "                forward_batch,\n"
        "                forward_batch.forward_mode.is_target_verify(),\n"
        "            ):",
    ),
    (
        RUNNER,
        "class DecodeCudaGraphRunner(",
        REPLAY_HELPER + "class DecodeCudaGraphRunner(",
    ),
    (
        RUNNER,
        "            with _xts_replay_context_if_absent(self.model_runner, forward_batch):",
        "            with _xts_replay_context_if_absent(\n"
        "                self.model_runner,\n"
        "                forward_batch,\n"
        "                forward_batch.forward_mode.is_target_verify(),\n"
        "            ):",
    ),
    (
        "srt/speculative/dspark_components/dspark_worker_v2.py",
        "        capture_decode_cuda_graph = self._decode_graph_allowed",
        "        import os as _xts_os\n\n"
        "        capture_decode_cuda_graph = (\n"
        "            self._decode_graph_allowed\n"
        '            and _xts_os.environ.get("XTS_DSPARK_DRAFT_GRAPH", "1") == "1"\n'
        "        )",
    ),
]


def patch_one(rel: str, old: str, new: str, check_only: bool) -> str:
    path = SGL / rel
    text = path.read_text()
    if new in text:
        return f"[skip] {rel}: already patched"
    if text.count(old) != 1:
        return f"[FAIL] {rel}: anchor found {text.count(old)} times"
    if check_only:
        return f"[todo] {rel}: patch pending"
    if not (pathlib.Path(str(path) + ".bak_dspark_musa").exists()):
        shutil.copyfile(path, str(path) + ".bak_dspark_musa")
    path.write_text(text.replace(old, new))
    diff = "".join(
        difflib.unified_diff(
            text.splitlines(True),
            text.replace(old, new).splitlines(True),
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
    for rel, old, new in PATCHES:
        msg = patch_one(rel, old, new, args.check)
        print(msg)
        failed += msg.startswith("[FAIL]")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
