#!/usr/bin/env python3
"""Apply Phase 3 latency control patches (DRAFT_EXTEND_V2 fix + mtp_loop_active_steps) cleanly on remote sgl-musa-0516."""

from __future__ import annotations

import pathlib
import shutil

SGL_SRT = pathlib.Path("/h/sgl-musa-0516/python/sglang/srt")


def main() -> int:
    targets = [
        SGL_SRT / "server_args.py",
        SGL_SRT / "models/qwen4_exp.py",
        SGL_SRT / "speculative/eagle_worker_v2.py",
        SGL_SRT / "speculative/eagle_worker.py",
        SGL_SRT / "model_executor/forward_batch_info.py",
    ]
    for p in targets:
        bak = p.with_name(p.name + ".bak_pre_p3")
        if not bak.exists():
            shutil.copy2(p, bak)
            print("Backed up", bak)

    # 1. server_args.py
    sa_p = SGL_SRT / "server_args.py"
    sa = sa_p.read_text(encoding="utf-8")
    sa_old = (
        '    mtp_halt_bias_init: A[\n'
        '        Optional[float],\n'
        '        "Initial bias for Stick-Breaking halt gate lambda_r (default 2.0).",\n'
        '    ] = None'
    )
    sa_new = (
        sa_old
        + '\n    mtp_loop_active_steps: A[\n'
        '        Optional[str],\n'
        '        "Looped MTP active draft_forward step indices (e.g. \'0,1\', \'none\', or \'all\').",\n'
        '    ] = None'
    )
    if "mtp_loop_active_steps" not in sa:
        assert sa.count(sa_old) == 1, f"sa_old count={sa.count(sa_old)}"
        sa_p.write_text(sa.replace(sa_old, sa_new, 1), encoding="utf-8")
        print("Patched server_args.py")
    else:
        print("server_args.py already patched")

    # 2. qwen4_exp.py
    qe_p = SGL_SRT / "models/qwen4_exp.py"
    qe = qe_p.read_text(encoding="utf-8")
    repls = [
        (
            "    halt_bias_init: float = 2.0\n",
            '    halt_bias_init: float = 2.0\n'
            '    active_steps: Optional[Tuple[int, ...]] = None\n\n\n'
            'def _parse_mtp_active_steps(raw: Optional[str]) -> Optional[Tuple[int, ...]]:\n'
            '    """Parse active draft step indices: None/\'all\' -> all steps, \'none\' -> (), or \'0,1\'."""\n'
            '    if raw is None:\n'
            '        return None\n'
            '    s = str(raw).strip().lower()\n'
            '    if not s or s == "all":\n'
            '        return None\n'
            '    if s == "none":\n'
            '        return ()\n'
            '    out = []\n'
            '    for part in s.split(","):\n'
            '        p = part.strip()\n'
            '        if not p:\n'
            '            continue\n'
            '        idx = int(p)\n'
            '        if idx < 0:\n'
            '            raise ValueError(f"mtp_loop_active_steps indices must be >= 0, got {idx}")\n'
            '        out.append(idx)\n'
            '    return tuple(sorted(set(out)))\n',
        ),
        (
            "    return _MTPLoopConfig(\n"
            "        steps=steps,\n"
            "        mode=mode,\n"
            "        gate=gate,\n"
            "        anchor=anchor,\n"
            "        loop_extend=loop_extend,\n"
            "        gate_type=gate_type,\n"
            "        use_self_query=use_self_query,\n"
            "        self_query_rank=self_query_rank,\n"
            "        mix_mode=mix_mode,\n"
            "        halt_bias_init=halt_bias_init,\n"
            "    )",
            '    cli_active_steps = (\n'
            '        getattr(server_args, "mtp_loop_active_steps", None) if server_args else None\n'
            '    )\n'
            '    active_steps_raw = (\n'
            '        cli_active_steps\n'
            '        if cli_active_steps is not None\n'
            '        else os.environ.get("QFNMX_MTP_LOOP_ACTIVE_STEPS")\n'
            '    )\n'
            '    active_steps = _parse_mtp_active_steps(active_steps_raw)\n\n'
            '    return _MTPLoopConfig(\n'
            '        steps=steps,\n'
            '        mode=mode,\n'
            '        gate=gate,\n'
            '        anchor=anchor,\n'
            '        loop_extend=loop_extend,\n'
            '        gate_type=gate_type,\n'
            '        use_self_query=use_self_query,\n'
            '        self_query_rank=self_query_rank,\n'
            '        mix_mode=mix_mode,\n'
            '        halt_bias_init=halt_bias_init,\n'
            '        active_steps=active_steps,\n'
            '    )',
        ),
        (
            "            self.mtp_halt_bias_init = loop_cfg.halt_bias_init\n",
            "            self.mtp_halt_bias_init = loop_cfg.halt_bias_init\n"
            "            self.mtp_loop_active_steps = loop_cfg.active_steps\n",
        ),
        (
            '                        "[LOOPED_MTP] enabled: steps=%d mode=%s gate_type=%s self_query=%s(rank=%d) mix_mode=%s gate=%.4f halt_bias=%.2f anchor=%.4f loop_extend=%s",\n'
            "                        self.mtp_loop_steps,\n"
            "                        self.mtp_loop_mode,\n"
            "                        self.mtp_loop_gate_type,\n"
            "                        self.mtp_use_self_query,\n"
            "                        self.mtp_self_query_rank,\n"
            "                        self.mtp_loop_mix_mode,\n"
            "                        self.mtp_loop_gate,\n"
            "                        self.mtp_halt_bias_init,\n"
            "                        self.mtp_loop_anchor,\n"
            "                        self.mtp_loop_extend,",
            '                        "[LOOPED_MTP] enabled: steps=%d mode=%s gate_type=%s self_query=%s(rank=%d) mix_mode=%s gate=%.4f halt_bias=%.2f anchor=%.4f loop_extend=%s active_steps=%s",\n'
            "                        self.mtp_loop_steps,\n"
            "                        self.mtp_loop_mode,\n"
            "                        self.mtp_loop_gate_type,\n"
            "                        self.mtp_use_self_query,\n"
            "                        self.mtp_self_query_rank,\n"
            "                        self.mtp_loop_mix_mode,\n"
            "                        self.mtp_loop_gate,\n"
            "                        self.mtp_halt_bias_init,\n"
            "                        self.mtp_loop_anchor,\n"
            "                        self.mtp_loop_extend,\n"
            "                        self.mtp_loop_active_steps,",
        ),
        (
            "            self.mtp_halt_bias_init = 2.0\n",
            "            self.mtp_halt_bias_init = 2.0\n"
            "            self.mtp_loop_active_steps = None\n",
        ),
        (
            "        _do_mtp_loop = (\n"
            "            self.is_nextn\n"
            "            and self.mtp_loop_steps > 1\n"
            "            and not forward_batch.forward_mode.is_idle()\n"
            "            and (self.mtp_loop_extend or not forward_batch.forward_mode.is_extend())\n"
            "        )",
            '        _fm = forward_batch.forward_mode\n'
            '        _is_draft_extend_v2 = (\n'
            '            _fm.is_draft_extend_v2() if hasattr(_fm, "is_draft_extend_v2") else False\n'
            '        )\n'
            '        _is_extend_like = _fm.is_extend() or _is_draft_extend_v2\n'
            '        _draft_step = getattr(forward_batch, "mtp_draft_step", None)\n'
            '        _active_steps = getattr(self, "mtp_loop_active_steps", None)\n'
            '        _step_active = (\n'
            '            _active_steps is None\n'
            '            or _is_extend_like\n'
            '            or (_draft_step is not None and _draft_step in _active_steps)\n'
            '        )\n'
            '        _do_mtp_loop = (\n'
            '            self.is_nextn\n'
            '            and self.mtp_loop_steps > 1\n'
            '            and not _fm.is_idle()\n'
            '            and (self.mtp_loop_extend or not _is_extend_like)\n'
            '            and _step_active\n'
            '        )',
        ),
    ]
    if "_parse_mtp_active_steps" not in qe:
        for idx, (old, new) in enumerate(repls):
            cnt = qe.count(old)
            assert cnt == 1, f"qwen4_exp repl[{idx}] count={cnt} for {old[:60]!r}"
            qe = qe.replace(old, new, 1)
        qe_p.write_text(qe, encoding="utf-8")
        print("Patched qwen4_exp.py")
    else:
        print("qwen4_exp.py already patched")

    # 3. eagle_worker_v2.py
    ew2_p = SGL_SRT / "speculative/eagle_worker_v2.py"
    ew2 = ew2_p.read_text(encoding="utf-8")
    ew2_old = (
        "            # Run forward under a per-step ForwardContext so the model layer\n"
        "            # reads attn_backends[i] for the i-th draft step, plus a canary\n"
        "            # index context so canary tracks which draft step is active.\n"
        "            canary_index_ctx = (\n"
        "                c.with_active_single_forward_manager(i)\n"
        "                if (c := self.draft_runner.canary_manager) is not None\n"
        "                else contextlib.nullcontext()\n"
        "            )\n"
        "            with (\n"
        "                forward_context(\n"
        "                    ForwardContext(\n"
        "                        attn_backend=self.draft_attn_backend.attn_backends[i]\n"
        "                    )\n"
        "                ),\n"
        "                canary_index_ctx,\n"
        "            ):\n"
        "                logits_output = self.draft_runner.forward(forward_batch).logits_output"
    )
    ew2_new = (
        "            # Run forward under a per-step ForwardContext so the model layer\n"
        "            # reads attn_backends[i] for the i-th draft step, plus a canary\n"
        "            # index context so canary tracks which draft step is active.\n"
        "            canary_index_ctx = (\n"
        "                c.with_active_single_forward_manager(i)\n"
        "                if (c := self.draft_runner.canary_manager) is not None\n"
        "                else contextlib.nullcontext()\n"
        "            )\n"
        "            forward_batch.mtp_draft_step = i\n"
        "            try:\n"
        "                with (\n"
        "                    forward_context(\n"
        "                        ForwardContext(\n"
        "                            attn_backend=self.draft_attn_backend.attn_backends[i]\n"
        "                        )\n"
        "                    ),\n"
        "                    canary_index_ctx,\n"
        "                ):\n"
        "                    logits_output = self.draft_runner.forward(forward_batch).logits_output\n"
        "            finally:\n"
        "                forward_batch.mtp_draft_step = None"
    )
    if "forward_batch.mtp_draft_step = i" not in ew2:
        assert ew2.count(ew2_old) == 1, f"ew2_old count={ew2.count(ew2_old)}"
        ew2_p.write_text(ew2.replace(ew2_old, ew2_new, 1), encoding="utf-8")
        print("Patched eagle_worker_v2.py")
    else:
        print("eagle_worker_v2.py already patched")

    # 4. eagle_worker.py
    ew1_p = SGL_SRT / "speculative/eagle_worker.py"
    ew1 = ew1_p.read_text(encoding="utf-8")
    ew1_old = (
        "            # Run forward\n"
        "            logits_output = self.draft_model_runner.forward(\n"
        "                forward_batch, skip_attn_backend_init=True\n"
        "            ).logits_output"
    )
    ew1_new = (
        "            # Run forward\n"
        "            forward_batch.mtp_draft_step = i\n"
        "            try:\n"
        "                logits_output = self.draft_model_runner.forward(\n"
        "                    forward_batch, skip_attn_backend_init=True\n"
        "                ).logits_output\n"
        "            finally:\n"
        "                forward_batch.mtp_draft_step = None"
    )
    if "forward_batch.mtp_draft_step = i" not in ew1:
        assert ew1.count(ew1_old) == 1, f"ew1_old count={ew1.count(ew1_old)}"
        ew1_p.write_text(ew1.replace(ew1_old, ew1_new, 1), encoding="utf-8")
        print("Patched eagle_worker.py")
    else:
        print("eagle_worker.py already patched")

    # 5. forward_batch_info.py
    fb_p = SGL_SRT / "model_executor/forward_batch_info.py"
    fb = fb_p.read_text(encoding="utf-8")
    fb_old = "    reuse_dsa_topk_indices: Optional[bool] = False\n"
    fb_new = (
        "    reuse_dsa_topk_indices: Optional[bool] = False\n"
        "    mtp_draft_step: Optional[int] = None\n"
    )
    if "mtp_draft_step:" not in fb:
        assert fb.count(fb_old) == 1, f"fb_old count={fb.count(fb_old)}"
        fb_p.write_text(fb.replace(fb_old, fb_new, 1), encoding="utf-8")
        print("Patched forward_batch_info.py")
    else:
        print("forward_batch_info.py already patched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
