#!/usr/bin/env python3
"""Idempotent hotfix removing broken host debug block inside Triton fused_moe_kernel."""

from __future__ import annotations

import argparse
import pathlib
import shutil
import sys


DEFAULT_TARGET = pathlib.Path(
    "/h/sgl-musa-0516/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py"
)
BACKUP_SUFFIX = ".bak_pre_dbg_fix"
START_MARKER = "    # ===== END TO BE REFACTORED ====\n"
END_MARKER = "    elif FUSE_SUM_ALL_REDUCE:\n"
CLEAN_PAIR = START_MARKER + END_MARKER


def _find_broken_span(src: str) -> tuple[int, int] | None:
    pos = 0
    while True:
        idx = src.find(START_MARKER, pos)
        if idx < 0:
            return None
        after_start = idx + len(START_MARKER)
        end_idx = src.find(END_MARKER, after_start)
        if end_idx >= 0 and end_idx - after_start < 2000:
            between = src[after_start:end_idx]
            if between == "":
                return (idx, idx)  # Already clean
            if "# QFNMX_DBG_ARGS" in between and 'globals().get("_qfnmx_dbg_done")' in between:
                return (after_start, end_idx)
            raise RuntimeError(
                f"Unexpected content between markers: {between[:200]!r}"
            )
        pos = after_start


def check_file(path: pathlib.Path) -> str:
    txt = path.read_text(encoding="utf-8")
    span = _find_broken_span(txt)
    if span is None:
        raise RuntimeError(f"Expected markers not found in {path}")
    if span[0] == span[1]:
        if "# QFNMX_DBG_ARGS" in txt:
            raise RuntimeError(f"Broken # QFNMX_DBG_ARGS still present elsewhere in {path}")
        return "patched"
    return "unpatched"


def apply_file(path: pathlib.Path) -> str:
    state = check_file(path)
    if state == "patched":
        return "already_patched"
    bak = path.with_name(path.name + BACKUP_SUFFIX)
    if not bak.exists():
        shutil.copy2(path, bak)
    txt = path.read_text(encoding="utf-8")
    span = _find_broken_span(txt)
    assert span is not None and span[1] > span[0]
    new_txt = txt[: span[0]] + txt[span[1] :]
    path.write_text(new_txt, encoding="utf-8")
    assert check_file(path) == "patched"
    return "patched"


def main() -> int:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--apply", action="store_true")
    ap.add_argument("--target", type=pathlib.Path, default=DEFAULT_TARGET)
    args = ap.parse_args()

    if not args.target.exists():
        print(f"[ERROR] missing {args.target}", file=sys.stderr)
        return 2
    if args.check:
        st = check_file(args.target)
        print(f"[CHECK] {args.target}: {st}")
        return 0 if st == "patched" else 1
    res = apply_file(args.target)
    print(f"[APPLY] {args.target}: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
