#!/usr/bin/env python3
"""Idempotent, GPU-agnostic DeepSeek-V4.1-Flash-1214 encoding patcher for SGLang.

Applies three cohesive updates to a target ``sglang/python/sglang`` tree:
  1. Installs the canonical ``srt/entrypoints/openai/encoding_dsv41.py``
     (anti-injection ``_Prompt``/``tokenize_prompt``, ``find_last_user_index``,
     ``ns::name`` namespaces, sorted parallel tool-result images, slow/mock
     tokenizer fallback, SGLang extensions preserved).
  2. Updates ``srt/entrypoints/openai/serving_chat.py`` to tokenize the intact
     ``_Prompt`` with ``encoding_dsv41.tokenize_prompt(..., image_token_id=...)``
     instead of calling ``str.replace()`` on it.
  3. Updates ``srt/entrypoints/openai/chat_encoding.py`` so ``encode_simple_chat``
     uses ``encoding_dsv41.tokenize_prompt`` for the ``dsv41`` spec.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import sys
from typing import NamedTuple

ENCODING_REL = Path("srt/entrypoints/openai/encoding_dsv41.py")


def _resolve_encoding_src() -> Path:
    here = Path(__file__).resolve()
    candidates = (
        here.parents[2] / "musa" / "src" / "python" / "sglang" / ENCODING_REL,
        here.parents[1] / "src" / "python" / "sglang" / ENCODING_REL,
    )
    for c in candidates:
        if c.is_file():
            return c
    return candidates[0]


REPO_ROOT = Path(__file__).resolve().parents[2]
ENCODING_SRC = _resolve_encoding_src()


class TextPatch(NamedTuple):
    """Single anchored text replacement in a target SGLang source file."""

    name: str
    rel_path: str
    marker: str
    absent_guard: str
    old: str
    new: str


TEXT_PATCHES: tuple[TextPatch, ...] = (
    TextPatch(
        name="dsv41_serving_chat_tokenize_prompt",
        rel_path="srt/entrypoints/openai/serving_chat.py",
        marker="encoding_dsv41.tokenize_prompt(",
        absent_guard="encoding_dsv41.encode_messages",
        old=(
            '                if media["images"]:\n'
            "                    if not is_multimodal:\n"
            '                        raise ValueError("image input is not supported for this model")\n'
            "                    image_data.extend(\n"
            '                        ImageData(url=image["url"]) for image in media["images"]\n'
            "                    )\n"
            "                    tokenizer = self.tokenizer_manager.tokenizer\n"
            "                    real_input = real_input.replace(\n"
            "                        encoding_dsv41.IMAGE_PLACEHOLDER,\n"
            "                        tokenizer.convert_ids_to_tokens(\n"
            "                            self.tokenizer_manager.image_token_id\n"
            "                        ),\n"
            "                    )\n"
            "                prompt_ids = self.tokenizer_manager.tokenizer.encode(real_input)\n"
        ),
        new=(
            "                image_token_id = None\n"
            '                if media["images"]:\n'
            "                    if not is_multimodal:\n"
            '                        raise ValueError("image input is not supported for this model")\n'
            "                    image_data.extend(\n"
            '                        ImageData(url=image["url"]) for image in media["images"]\n'
            "                    )\n"
            "                    image_token_id = self.tokenizer_manager.image_token_id\n"
            "                prompt_ids = encoding_dsv41.tokenize_prompt(\n"
            "                    real_input,\n"
            "                    self.tokenizer_manager.tokenizer,\n"
            "                    image_token_id=image_token_id,\n"
            "                )\n"
        ),
    ),
    TextPatch(
        name="dsv41_chat_encoding_tokenize_prompt",
        rel_path="srt/entrypoints/openai/chat_encoding.py",
        marker="return encoding_dsv41.tokenize_prompt(real_input, tokenizer)",
        absent_guard="encoding_dsv41.encode_messages",
        old=(
            '        elif spec == "dsv41":\n'
            "            real_input = encoding_dsv41.encode_messages(\n"
            "                messages, thinking_mode=thinking_mode\n"
            "            )\n"
            "        else:\n"
        ),
        new=(
            '        elif spec == "dsv41":\n'
            "            real_input = encoding_dsv41.encode_messages(\n"
            "                messages, thinking_mode=thinking_mode\n"
            "            )\n"
            "            return encoding_dsv41.tokenize_prompt(real_input, tokenizer)\n"
            "        else:\n"
        ),
    ),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _backup_once(path: Path) -> None:
    if not path.is_file():
        return
    bak = path.with_name(path.name + ".bak_pre_1214")
    if not bak.exists():
        shutil.copy2(path, bak)


def apply_or_check(
    sglang_root: Path,
    check_only: bool = False,
    allow_missing_dsv41: bool = False,
) -> int:
    """Apply or verify the 1214 encoding patches against ``sglang_root``.

    Returns 0 when all applicable entries are installed or cleanly skipped,
    and 1 if any entry is pending (under ``--check``) or fails validation.
    """
    if not ENCODING_SRC.is_file():
        print(f"[FAIL] dsv41_encoding_1214_module: missing source {ENCODING_SRC}", file=sys.stderr)
        return 1

    enc_dst = sglang_root / ENCODING_REL
    if allow_missing_dsv41 and not enc_dst.is_file():
        print("[skip] dsv41_encoding_1214_module (dsv41 absent in target tree)")
        return 0

    ok = True
    src_sha = _sha256(ENCODING_SRC)
    dst_sha = _sha256(enc_dst) if enc_dst.is_file() else None

    if dst_sha == src_sha:
        print("[skip] dsv41_encoding_1214_module")
    elif check_only:
        print(f"[pend] dsv41_encoding_1214_module ({ENCODING_REL.as_posix()})")
        ok = False
    else:
        _backup_once(enc_dst)
        enc_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ENCODING_SRC, enc_dst)
        print("[ ok ] dsv41_encoding_1214_module")

    for p in TEXT_PATCHES:
        fpath = sglang_root / p.rel_path
        if not fpath.is_file():
            if allow_missing_dsv41:
                print(f"[skip] {p.name} (dsv41 absent)")
                continue
            print(f"[FAIL] {p.name}: missing file {fpath}", file=sys.stderr)
            ok = False
            continue

        text = fpath.read_text(encoding="utf-8")
        if p.marker in text:
            print(f"[skip] {p.name}")
            continue

        if allow_missing_dsv41 and p.absent_guard not in text:
            print(f"[skip] {p.name} (dsv41 absent)")
            continue

        cnt = text.count(p.old)
        if cnt != 1:
            print(
                f"[FAIL] {p.name}: expected 1 anchor in {fpath}, found {cnt}",
                file=sys.stderr,
            )
            ok = False
            continue

        if check_only:
            print(f"[pend] {p.name} ({p.rel_path})")
            ok = False
            continue

        _backup_once(fpath)
        fpath.write_text(text.replace(p.old, p.new, 1), encoding="utf-8")
        print(f"[ ok ] {p.name}")

    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Idempotent DeepSeek-V4.1-Flash-1214 encoding patcher for SGLang."
    )
    ap.add_argument(
        "--sglang-root",
        type=Path,
        required=True,
        help="Path to sglang/python/sglang directory",
    )
    ap.add_argument("--check", action="store_true", help="Check status without modifying files")
    ap.add_argument(
        "--allow-missing-dsv41",
        action="store_true",
        help="Skip cleanly if target SGLang tree lacks DeepSeek-V4.1 encoding files",
    )
    args = ap.parse_args(argv)
    return apply_or_check(
        args.sglang_root.expanduser().resolve(),
        check_only=args.check,
        allow_missing_dsv41=args.allow_missing_dsv41,
    )


if __name__ == "__main__":
    raise SystemExit(main())
