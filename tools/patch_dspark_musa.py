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
    (
        "srt/models/deepseek_v4.py",
        # Gate #2: every eager break in this file resolves its batch from the
        # tc-piecewise context. Under DSPARK the target *verify* graph is
        # captured before any tail-replay scope installs that context, so the
        # warmup pass raises AttributeError('NoneType' has no 'forward_batch').
        # The breaks are graph breaks: their buffers are rewritten on every
        # replay, hence skipping the capture-time pass is safe.
        "    forward_batch = get_tc_piecewise_forward_context().forward_batch",
        "    _xts_ctx = get_tc_piecewise_forward_context()\n"
        "    if _xts_ctx is None:\n"
        "        return\n"
        "    forward_batch = _xts_ctx.forward_batch",
        "all",
    ),
    (
        "srt/arg_groups/speculative_hook.py",
        # Gate #1: server-arg validation refuses any device string other than
        # cuda/npu/xpu, so DSPARK cannot even be requested on MUSA.
        # platform=musa is reported as device="musa" (verified: get_device()).
        'if not cfg.device.startswith(("cuda", "npu", "xpu")):',
        'if not cfg.device.startswith(("cuda", "npu", "xpu", "musa")):',
    ),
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
