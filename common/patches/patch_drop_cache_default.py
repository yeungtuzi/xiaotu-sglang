#!/usr/bin/env python3
"""Idempotent, GPU-agnostic patcher enabling --weight-loader-drop-cache-after-load by default.

On hybrid CPU/GPU MoE hosts, reading 500+ GiB safetensors shards leaves Linux OS
page cache pinned on the NUMA nodes of the loader ranks (e.g. Node 0 / Node 4),
crowding host RAM without benefiting CPU inference (which uses pinned/THP shards
and O_DIRECT Engram). Enabling ``posix_fadvise(DONTNEED)`` per shard by default
prevents page-cache bloat while preserving ``--no-weight-loader-drop-cache-after-load``.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
from typing import NamedTuple


class PatchEntry(NamedTuple):
    name: str
    marker: str
    old: str
    new: str


MODEL_FIELDS_REL = "srt/arg_groups/fields/model.py"

PATCHES: tuple[PatchEntry, ...] = (
    PatchEntry(
        name="model_drop_cache_imports",
        marker="import argparse",
        old="import msgspec\n",
        new="import argparse\n\nimport msgspec\n",
    ),
    PatchEntry(
        name="model_drop_cache_default_true",
        marker="pass --no-weight-loader-drop-cache-after-load to disable",
        old=(
            "    weight_loader_drop_cache_after_load: A[\n"
            '        bool, "Call posix_fadvise(DONTNEED) on each safetensors shard after loading it."\n'
            "    ] = False\n"
        ),
        new=(
            "    weight_loader_drop_cache_after_load: A[\n"
            "        bool,\n"
            "        Arg(\n"
            '            help="Call posix_fadvise(DONTNEED) on each safetensors shard after loading it (enabled by default in xiaotu-sglang; pass --no-weight-loader-drop-cache-after-load to disable).",\n'
            "            action=argparse.BooleanOptionalAction,\n"
            "        ),\n"
            "    ] = True\n"
        ),
    ),
)


def _backup_once(path: Path) -> None:
    if not path.is_file():
        return
    bak = path.with_name(path.name + ".bak_pre_drop_cache")
    if not bak.exists():
        shutil.copy2(path, bak)


def apply_or_check(
    sgl_root: Path, check_only: bool = False, allow_missing_target: bool = False
) -> int:
    fpath = sgl_root / MODEL_FIELDS_REL
    if not fpath.is_file():
        if allow_missing_target:
            print(f"[skip] drop_cache_default ({MODEL_FIELDS_REL} absent)")
            return 0
        print(f"[FAIL] drop_cache_default: missing {fpath}", file=sys.stderr)
        return 1

    ok = True
    for p in PATCHES:
        text = fpath.read_text(encoding="utf-8")
        if p.marker in text:
            print(f"[skip] {p.name}")
            continue
        if p.name == "model_drop_cache_default_true" and "weight_loader_drop_cache_after_load:" not in text:
            if allow_missing_target:
                print(f"[skip] {p.name} (field absent)")
                continue
        cnt = text.count(p.old)
        if cnt != 1:
            print(f"[FAIL] {p.name}: anchor count {cnt} in {fpath}", file=sys.stderr)
            ok = False
            continue
        if check_only:
            print(f"[pend] {p.name} ({MODEL_FIELDS_REL})")
            ok = False
            continue
        _backup_once(fpath)
        fpath.write_text(text.replace(p.old, p.new, 1), encoding="utf-8")
        print(f"[ ok ] {p.name}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Set weight_loader_drop_cache_after_load=True by default in SGLang."
    )
    ap.add_argument("--sglang-root", type=Path, required=True, help="Path to sglang/python/sglang")
    ap.add_argument("--check", action="store_true", help="Check status without modifying files")
    ap.add_argument(
        "--allow-missing-target",
        action="store_true",
        help="Skip cleanly if target SGLang tree lacks fields/model.py or the field",
    )
    args = ap.parse_args(argv)
    return apply_or_check(
        args.sglang_root.expanduser().resolve(),
        check_only=args.check,
        allow_missing_target=args.allow_missing_target,
    )


if __name__ == "__main__":
    raise SystemExit(main())
