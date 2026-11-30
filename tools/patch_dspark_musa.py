#!/usr/bin/env python3
"""Idempotent source patches for running DSPARK speculative decoding on MUSA.

Runs *inside* container ``sgl52run``; the fork at ``/h/sglang-qsa/python/sglang``
is not a git checkout, so each change is an anchored literal rewrite with a
short marker for idempotency. The anchors (``OLD``) were captured against the
image's original sources on 2026-11-30; ``NEW`` values are byte-identical to
what is deployed, so ``--check`` on a patched tree reports ``[skip]`` for every
entry.

Usage::

    python3 patch_dspark_musa.py --check   # verify only (exit 0 = all applied)
    python3 patch_dspark_musa.py           # apply pending patches

Contract per entry ``(rel_path, marker, old, new)``:

* ``marker`` in file -> ``[skip]`` (already applied)
* else ``old`` must occur exactly once -> rewrite to ``new`` (saves ``.bak_dspark_musa``)
* else ``[FAIL]`` (non-zero exit) -- never guess, inspect the file.

Patch set
---------
1. ``speculative_hook``: accept ``device="musa"`` for DSPARK.
2. ``dspark_worker_v2``: ``XTS_DSPARK_DRAFT_GRAPH=0`` skips the draft graph.
3. ``decode_cuda_graph_runner``: publish the tc-piecewise context around graph
   replay (eager breaks execute outside the model forward; only target-verify
   needs it).
4. ``deepseek_v4``: import ``set_tc_piecewise_forward_context``, install the
   context around the inner model forward, and add ``XTS_DSPARK_DIAG=1``
   shape tracing in ``_postprocess_output``.
5. ``deepseek_v4_backend``: upgrade ``DSV4RawVerifyMetadata`` inside the eager
   attention break (the in-graph path already upgrades it).
6. ``dspark_verify``: ``XTS_DSPARK_DIAG=1`` summary print of the verify output.
7. ``breakable_cuda_graph_backend``: token-row accounting for dataclass outputs.
   A spec verify body returns ``bs * width`` rows while the graph key counts
   requests; the shared output buffer is sized for the widest captured shape.
"""


from __future__ import annotations

import argparse
import difflib
import pathlib
import shutil
import sys

SGL = pathlib.Path("/h/sglang-qsa/python/sglang")

ATTN_OLD = '        layer_id = layer.layer_id\n        metadata = self.forward_metadata\n        core_attn_metadata = metadata.core_attn_metadata'
ATTN_NEW = '        layer_id = layer.layer_id\n        metadata = self.forward_metadata\n        # XTS_DSPARK_MUSA_VERIFY_ATTN: the eager verify break runs outside the\n        # captured segment, where init_forward_metadata_in_graph has already\n        # upgraded Raw->Full; do the same upgrade here before reading fields.\n        if type(metadata).__name__ == "DSV4RawVerifyMetadata":\n            metadata = self.make_forward_metadata_from_raw_verify(\n                raw_metadata=metadata,\n                online_c128_state_slot_offset=self.online_c128_mtp.state_slot_offset(),\n            )\n            self.forward_metadata = metadata\n            self.tail_forward_metadata = None\n        core_attn_metadata = metadata.core_attn_metadata'

OLD = {'hook': '    if not cfg.device.startswith(("cuda", "npu", "xpu")):',
 'worker': '        capture_decode_cuda_graph = self._decode_graph_allowed',
 'runner_cls': 'class DecodeCudaGraphRunner(',
 'runner_replay': '            output = self.backend.replay(self._replay_graph_key, '
                  'forward_batch)\n',
 'model_import': 'from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph '
                 'import (\n'
                 '    get_tc_piecewise_forward_context,\n'
                 ')',
 'model_cls': 'class DeepseekV4ForCausalLM(nn.Module):',
 'model_call': '        with get_attn_tp_context().maybe_input_scattered(forward_batch):\n'
               '            hidden_states = self.model.forward(\n'
               '                input_ids, positions, forward_batch, input_embeds, '
               'pp_proxy_tensors\n'
               '            )',
 'model_diag': '        hidden_states, pre_hc_head = hidden_states\n',
 'verify_cls': 'class TargetVerifyExecutor',
 'verify_diag': '        if sampling_info is not None:\n'
                '            apply_dflash_verify_logits_adjustments(',
 'bcg_rows': '        if isinstance(output, (list, tuple)) and output:\n'
             '            return min(self._output_rows(o, cap) for o in output if o is not None)\n'
             '        return cap\n',
 'bcg_cap': '            if capacity_rows is None:\n'
            '                capacity_rows = size\n'
            '            self._shared_output_buffer = self._alloc_full_buffer('}

NEW = {'hook': '    if not cfg.device.startswith(("cuda", "npu", "xpu", "musa")):',
 'worker': '        import os as _xts_os\n'
           '\n'
           '        capture_decode_cuda_graph = (\n'
           '            self._decode_graph_allowed\n'
           '            and _xts_os.environ.get("XTS_DSPARK_DRAFT_GRAPH", "1") == "1"\n'
           '        )',
 'runner_cls': '_XTS_REPLAY_LAYER_CACHE = {}\n'
               '\n'
               '\n'
               'def _xts_resolve_layers_owner(model):\n'
               '    """Return an object exposing ``.layers`` for '
               '``compute_attention_and_moe_layers``.\n'
               '\n'
               '    The target stack nests its blocks under ``.model`` (``DeepseekV4ForCausalLM``\n'
               '    -> ``DeepseekV4Model.layers``), while the DSPARK draft\n'
               '    (``DeepseekV4ForCausalLMDSpark``) has no ``.model`` and keeps its blocks in\n'
               '    ``.stages``. Returns ``None`` when neither shape is present.\n'
               '    """\n'
               '    from types import SimpleNamespace\n'
               '\n'
               '    seen = set()\n'
               '    cur = model\n'
               '    while cur is not None and id(cur) not in seen:\n'
               '        seen.add(id(cur))\n'
               '        if getattr(cur, "layers", None) is not None:\n'
               '            return cur\n'
               '        stages = getattr(cur, "stages", None)\n'
               '        if stages is not None:\n'
               '            return SimpleNamespace(layers=stages)\n'
               '        cur = getattr(cur, "model", None)\n'
               '    return None\n'
               '\n'
               '\n'
               'def _xts_replay_context_if_absent(model_runner, forward_batch, apply=True):\n'
               '    """Install the tc_piecewise context for graph replay. '
               '(XTS_DSPARK_MUSA_REPLAY_CTX)\n'
               '\n'
               '    Eager breaks stored in a breakable graph are re-executed on every replay,\n'
               '    outside the captured model forward, so they need the same context the eager\n'
               '    path installs. Bundles are cached per runner: the target and the DSPARK draft\n'
               '    runner resolve to different layer sets.\n'
               '    """\n'
               '    from contextlib import nullcontext\n'
               '\n'
               '    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph '
               'import (\n'
               '        get_tc_piecewise_forward_context,\n'
               '        set_tc_piecewise_forward_context,\n'
               '    )\n'
               '\n'
               '    if not apply or get_tc_piecewise_forward_context() is not None:\n'
               '        return nullcontext()\n'
               '    owner = _xts_resolve_layers_owner(getattr(model_runner, "model", None))\n'
               '    if owner is None:\n'
               '        return nullcontext()\n'
               '    layers = _XTS_REPLAY_LAYER_CACHE.get(id(model_runner))\n'
               '    if layers is None:\n'
               '        from sglang.srt.model_executor.model_runner_components.layer_setup import '
               '(\n'
               '            compute_attention_and_moe_layers,\n'
               '        )\n'
               '\n'
               '        layers = compute_attention_and_moe_layers(owner)\n'
               '        _XTS_REPLAY_LAYER_CACHE[id(model_runner)] = layers\n'
               '    return set_tc_piecewise_forward_context(\n'
               '        forward_batch,\n'
               '        layers.attention_layers,\n'
               '        None,\n'
               '        layers.moe_layers,\n'
               '        layers.moe_fusions,\n'
               '        dsa_indexers=layers.dsa_indexers,\n'
               '        mha_companion_layers=layers.mha_companion_layers,\n'
               '    )\n'
               '\n'
               '\n'
               'class DecodeCudaGraphRunner(',
 'runner_replay': '            with _xts_replay_context_if_absent(\n'
                  '                self.model_runner,\n'
                  '                forward_batch,\n'
                  '                forward_batch.forward_mode.is_target_verify(),\n'
                  '            ):\n'
                  '                output = self.backend.replay(self._replay_graph_key, '
                  'forward_batch)\n',
 'model_import': 'from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph '
                 'import (\n'
                 '    get_tc_piecewise_forward_context,\n'
                 '    set_tc_piecewise_forward_context,\n'
                 ')',
 'model_cls': '_XTS_LAYERS = None\n'
              '\n'
              '\n'
              'def _xts_diag_on() -> bool:\n'
              '    import os as _os\n'
              '\n'
              '    return _os.environ.get("XTS_DSPARK_DIAG", "0") == "1"\n'
              '\n'
              '\n'
              'def _xts_piecewise_context_if_absent(layer_model, forward_batch, apply=True):\n'
              '    """Publish the tc_piecewise context for DSPARK target-verify. '
              '(XTS_DSPARK_MUSA_VERIFY_CTX)"""\n'
              '    global _XTS_LAYERS\n'
              '    if not apply or get_tc_piecewise_forward_context() is not None:\n'
              '        return nullcontext()\n'
              '    if _XTS_LAYERS is None:\n'
              '        from sglang.srt.model_executor.model_runner_components.layer_setup import '
              '(\n'
              '            compute_attention_and_moe_layers,\n'
              '        )\n'
              '\n'
              '        _XTS_LAYERS = compute_attention_and_moe_layers(layer_model)\n'
              '    layers = _XTS_LAYERS\n'
              '    return set_tc_piecewise_forward_context(\n'
              '        forward_batch,\n'
              '        layers.attention_layers,\n'
              '        None,\n'
              '        layers.moe_layers,\n'
              '        layers.moe_fusions,\n'
              '        dsa_indexers=layers.dsa_indexers,\n'
              '        mha_companion_layers=layers.mha_companion_layers,\n'
              '    )\n'
              '\n'
              '\n'
              'class DeepseekV4ForCausalLM(nn.Module):',
 'model_call': '        with get_attn_tp_context().maybe_input_scattered(forward_batch):\n'
               '            with _xts_piecewise_context_if_absent(\n'
               '                self.model,\n'
               '                forward_batch,\n'
               '                forward_batch.forward_mode.is_target_verify(),\n'
               '            ):\n'
               '                hidden_states = self.model.forward(\n'
               '                    input_ids, positions, forward_batch, input_embeds, '
               'pp_proxy_tensors\n'
               '                )',
 'model_diag': '        if _xts_diag_on():\n'
               '            _hs = hidden_states\n'
               '            print(\n'
               '                "[xts-diag-post]",\n'
               '                forward_batch.forward_mode,\n'
               '                "ids", tuple(input_ids.shape),\n'
               '                "hs", (\n'
               '                    [tuple(h.shape) for h in _hs]\n'
               '                    if isinstance(_hs, (tuple, list))\n'
               '                    else tuple(_hs.shape)\n'
               '                ),\n'
               '                "ntr", getattr(\n'
               '                    getattr(forward_batch, "spec_info", None), '
               '"num_tokens_per_req", None\n'
               '                ),\n'
               '                "bs", forward_batch.batch_size,\n'
               '                flush=True,\n'
               '            )\n'
               '        hidden_states, pre_hc_head = hidden_states\n',
 'verify_cls': '\n'
               '\n'
               'def _xts_diag_enabled() -> bool:\n'
               '    import os as _os\n'
               '\n'
               '    return _os.environ.get("XTS_DSPARK_DIAG", "0") == "1"\n'
               '\n'
               'class TargetVerifyExecutor',
 'verify_diag': '        if _xts_diag_enabled():\n'
                '            _lo = result.logits_output\n'
                '            _ntl = getattr(_lo, "next_token_logits", None)\n'
                '            _rs = getattr(_lo, "logits", None)\n'
                '            print(\n'
                '                "[xts-diag] verify out: next_token_logits="\n'
                '                f"{None if _ntl is None else tuple(_ntl.shape)} "\n'
                '                f"logits={None if _rs is None else tuple(_rs.shape)} "\n'
                '                f"batch_size={batch.batch_size()} verify_w={verify_w} "\n'
                '                f"can_graph={result.can_run_cuda_graph} "\n'
                '                f"wid={getattr(verify_input, \'num_tokens_per_req\', None)}",\n'
                '                flush=True,\n'
                '            )\n'
                '        if sampling_info is not None:\n'
                '            apply_dflash_verify_logits_adjustments(',
 'bcg_rows': '        if isinstance(output, (list, tuple)) and output:\n'
             '            return min(self._output_rows(o, cap) for o in output if o is not None)\n'
             '        # _xts_token_rows: a graph key carries the request count, but a spec\n'
             '        # target-verify (or draft) body returns `bs * width` token rows in a\n'
             '        # LogitsProcessorOutput dataclass. Reporting `cap` truncated the output\n'
             '        # to one row on MUSA ("expected 6, got 1").\n'
             '        import dataclasses as _dc\n'
             '\n'
             '        if _dc.is_dataclass(output):\n'
             '            # Take the largest row count across row-major fields: verify bodies\n'
             '            # fill both `next_token_logits` and `hidden_states` with `bs*width`\n'
             '            # rows, while a draft graph may fill only the hidden states.\n'
             '            _rows = [\n'
             '                _v.shape[0]\n'
             '                for _f in _dc.fields(output)\n'
             '                for _v in (getattr(output, _f.name),)\n'
             '                if torch.is_tensor(_v) and _v.dim() > 1 and _v.shape[0] > 0\n'
             '            ]\n'
             '            if _rows:\n'
             '                return max(_rows)\n'
             '        return cap\n',
 'bcg_cap': '            if capacity_rows is None:\n'
            '                capacity_rows = size\n'
            '            # _xts_token_rows: size the shared output buffer for the widest\n'
            '            # captured shape (request count x per-request width), otherwise a\n'
            "            # spec verify body's `bs * width` rows do not fit.\n"
            '            _xts_width = (\n'
            '                getattr(self._cuda_graph_runner, "captured_req_width", 1) or 1\n'
            '            )\n'
            '            if _xts_width > 1:\n'
            '                _xts_bs = getattr(self._cuda_graph_runner, "capture_bs", None)\n'
            '                _xts_bs = tuple(_xts_bs) if _xts_bs else (size,)\n'
            '                capacity_rows = max(capacity_rows, max(_xts_bs) * _xts_width)\n'
            '            self._shared_output_buffer = self._alloc_full_buffer('}

PATCHES = [('srt/arg_groups/speculative_hook.py', '("cuda", "npu", "xpu", "musa")', 'hook'),
 ('srt/speculative/dspark_components/dspark_worker_v2.py', 'XTS_DSPARK_DRAFT_GRAPH', 'worker'),
 ('srt/model_executor/runner/decode_cuda_graph_runner.py', 'XTS_DSPARK_MUSA_REPLAY_CTX', 'runner_cls'),
 ('srt/model_executor/runner/decode_cuda_graph_runner.py',
  'with _xts_replay_context_if_absent(',
  'runner_replay'),
 ('srt/models/deepseek_v4.py', 'XTS_DSPARK_MUSA_VERIFY_CTX', 'model_cls'),
 ('srt/models/deepseek_v4.py', 'set_tc_piecewise_forward_context,', 'model_import'),
 ('srt/models/deepseek_v4.py', 'with _xts_piecewise_context_if_absent(', 'model_call'),
 ('srt/models/deepseek_v4.py', '"[xts-diag-post]"', 'model_diag'),
 ('srt/layers/attention/deepseek_v4_backend.py', 'XTS_DSPARK_MUSA_VERIFY_ATTN', None),
 ('srt/speculative/dspark_components/dspark_verify.py', 'def _xts_diag_enabled(', 'verify_cls'),
 ('srt/speculative/dspark_components/dspark_verify.py', '"[xts-diag] verify out:', 'verify_diag'),
 ('srt/model_executor/runner_backend/breakable_cuda_graph_backend.py',
  '_xts_token_rows: a graph key carries',
  'bcg_rows'),
 ('srt/model_executor/runner_backend/breakable_cuda_graph_backend.py',
  '_xts_token_rows: size the shared output buffer',
  'bcg_cap')]


def apply_one(rel: str, marker: str, old: str, new: str, check_only: bool) -> str:
    path = SGL / rel
    text = path.read_text()
    if marker in text:
        return f"[skip] {rel}: already applied ({marker[:44]!r})"
    hits = text.count(old)
    if hits != 1:
        return f"[FAIL] {rel}: anchor matches {hits} times ({old[:44]!r})"
    if check_only:
        return f"[todo] {rel}: pending ({marker[:44]!r})"
    shutil.copyfile(path, str(path) + ".bak_dspark_musa")
    updated = text.replace(old, new)
    path.write_text(updated)
    diff = "".join(
        difflib.unified_diff(
            text.splitlines(True),
            updated.splitlines(True),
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
    for rel, marker, key in PATCHES:
        if key is None:
            old, new = ATTN_OLD, ATTN_NEW
        else:
            old, new = OLD[key], NEW[key]
        msg = apply_one(rel, marker, old, new, args.check)
        print(msg)
        failed += msg.startswith("[FAIL]")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
