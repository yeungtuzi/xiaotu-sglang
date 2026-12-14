#!/usr/bin/env python3
"""Idempotent, GPU-agnostic Qwen4 thinking/reasoning_effort patcher for serving_chat.py.

Applies three cohesive edits to ``srt/entrypoints/openai/serving_chat.py``:
  1. Adds ``_sanitize_qwen4_template_kwargs`` (maps OpenAI/Anthropic ``thinking``,
     ``clear_thinking``, and ``reasoning_effort`` strings/floats onto Qwen4's
     ``enable_thinking`` / ``preserve_thinking`` / ``reasoning_effort`` kwargs and
     filters unsupported kwargs for ``Qwen4Tokenizer``).
  2. Invokes ``OpenAIServingChat._sanitize_qwen4_template_kwargs(self, template_kwargs)``
     at the top of ``_render_and_encode_chat_template`` (class-qualified so stub
     callers like ``SimpleNamespace`` in unit tests also work, and upgrades any
     legacy ``self._sanitize_qwen4_template_kwargs(...)`` call).
  3. Adds a ``Qwen4Tokenizer`` branch in ``_get_reasoning_from_request`` so Qwen4
     thinking toggle respects ``reasoning_effort``, ``enable_thinking``, and
     ``thinking`` request parameters.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
from typing import NamedTuple


class TextPatch(NamedTuple):
    """Single anchored text replacement in serving_chat.py."""

    name: str
    marker: str
    absent_guard: str
    old_variants: tuple[str, ...]
    new: str


TARGET_REL = Path("srt/entrypoints/openai/serving_chat.py")

PATCHES: tuple[TextPatch, ...] = (
    TextPatch(
        name="qwen4_serving_chat_sanitize_method",
        marker="def _sanitize_qwen4_template_kwargs(",
        absent_guard="def _render_and_encode_chat_template(",
        old_variants=(
            (
                "            stop=stop,\n"
                "        )\n\n"
                "    def _render_and_encode_chat_template(\n"
            ),
        ),
        new=(
            "            stop=stop,\n"
            "        )\n\n"
            "    def _sanitize_qwen4_template_kwargs(\n"
            "        self, template_kwargs: Dict[str, Any]\n"
            "    ) -> Dict[str, Any]:\n"
            "        if (\n"
            '            getattr(type(self.tokenizer_manager.tokenizer), "__name__", "")\n'
            '            != "Qwen4Tokenizer"\n'
            "        ):\n"
            "            return template_kwargs\n"
            "        tk = dict(template_kwargs)\n"
            '        thinking_val = tk.pop("thinking", None)\n'
            '        if "enable_thinking" not in tk and thinking_val is not None:\n'
            "            if isinstance(thinking_val, bool):\n"
            '                tk["enable_thinking"] = thinking_val\n'
            "            elif isinstance(thinking_val, dict):\n"
            '                t_type = str(thinking_val.get("type", "")).strip().lower()\n'
            '                if t_type == "enabled":\n'
            '                    tk["enable_thinking"] = True\n'
            '                elif t_type == "disabled":\n'
            '                    tk["enable_thinking"] = False\n'
            '                elif isinstance(thinking_val.get("enabled"), bool):\n'
            '                    tk["enable_thinking"] = thinking_val["enabled"]\n'
            '        clear_thinking_val = tk.pop("clear_thinking", None)\n'
            '        if "preserve_thinking" not in tk and isinstance(clear_thinking_val, bool):\n'
            '            tk["preserve_thinking"] = not clear_thinking_val\n'
            '        effort = tk.get("reasoning_effort")\n'
            "        if effort is not None:\n"
            "            if isinstance(effort, str):\n"
            "                effort_map = {\n"
            '                    "none": "off",\n'
            '                    "off": "off",\n'
            '                    "disabled": "off",\n'
            '                    "minimal": "low",\n'
            '                    "low": "low",\n'
            '                    "medium": "high",\n'
            '                    "mid": "high",\n'
            '                    "default": "high",\n'
            '                    "high": "high",\n'
            '                    "xhigh": "xhigh",\n'
            '                    "max": "xhigh",\n'
            "                }\n"
            '                tk["reasoning_effort"] = effort_map.get(effort.strip().lower(), effort)\n'
            "            elif isinstance(effort, (int, float)) and not isinstance(effort, bool):\n"
            "                if effort <= 0:\n"
            '                    tk["reasoning_effort"] = "off"\n'
            "                elif effort <= 0.35:\n"
            '                    tk["reasoning_effort"] = "low"\n'
            "                elif effort <= 0.85:\n"
            '                    tk["reasoning_effort"] = "high"\n'
            "                else:\n"
            '                    tk["reasoning_effort"] = "xhigh"\n'
            '        if tk.get("reasoning_effort") == "off" and tk.get("enable_thinking") is True:\n'
            '            tk["enable_thinking"] = False\n'
            '        elif tk.get("enable_thinking") is False and tk.get("reasoning_effort") not in (\n'
            "            None,\n"
            '            "off",\n'
            "        ):\n"
            '            tk["reasoning_effort"] = "off"\n'
            "        allowed_keys = {\n"
            '            "enable_thinking",\n'
            '            "reasoning_effort",\n'
            '            "preserve_thinking",\n'
            '            "padding",\n'
            '            "truncation",\n'
            '            "max_length",\n'
            '            "return_tensors",\n'
            "        }\n"
            "        return {k: v for k, v in tk.items() if k in allowed_keys}\n\n"
            "    def _render_and_encode_chat_template(\n"
        ),
    ),
    TextPatch(
        name="qwen4_serving_chat_sanitize_call",
        marker=(
            "template_kwargs = OpenAIServingChat._sanitize_qwen4_template_kwargs(\n"
            "            self, template_kwargs\n"
            "        )"
        ),
        absent_guard="def _render_and_encode_chat_template(",
        old_variants=(
            (
                "        use_cache: bool,\n"
                "    ) -> tuple[List[int], Optional[str]]:\n"
                "        template_kwargs = self._sanitize_qwen4_template_kwargs(template_kwargs)\n"
                "        cache_key = None\n"
            ),
            (
                "        use_cache: bool,\n"
                "    ) -> tuple[List[int], Optional[str]]:\n"
                "        cache_key = None\n"
            ),
        ),
        new=(
            "        use_cache: bool,\n"
            "    ) -> tuple[List[int], Optional[str]]:\n"
            "        template_kwargs = OpenAIServingChat._sanitize_qwen4_template_kwargs(\n"
            "            self, template_kwargs\n"
            "        )\n"
            "        cache_key = None\n"
        ),
    ),
    TextPatch(
        name="qwen4_serving_chat_reasoning_toggle",
        marker='== "Qwen4Tokenizer"\n        ):\n            effort = request.reasoning_effort',
        absent_guard="def _get_reasoning_from_request(",
        old_variants=(
            (
                "        if not self.reasoning_parser:\n"
                "            return False\n\n"
                '        if self.reasoning_parser == "iquest_q1":\n'
            ),
        ),
        new=(
            "        if not self.reasoning_parser:\n"
            "            return False\n\n"
            "        if (\n"
            '            getattr(type(self.tokenizer_manager.tokenizer), "__name__", "")\n'
            '            == "Qwen4Tokenizer"\n'
            "        ):\n"
            "            effort = request.reasoning_effort\n"
            '            if isinstance(effort, str) and effort.strip().lower() in (\n'
            '                "off",\n'
            '                "none",\n'
            '                "disabled",\n'
            "            ):\n"
            "                return False\n"
            "            if (\n"
            "                isinstance(effort, (int, float))\n"
            "                and not isinstance(effort, bool)\n"
            "                and effort <= 0\n"
            "            ):\n"
            "                return False\n"
            "            ctk = request.chat_template_kwargs or {}\n"
            '            ctk_effort = ctk.get("reasoning_effort")\n'
            '            if isinstance(ctk_effort, str) and ctk_effort.strip().lower() in (\n'
            '                "off",\n'
            '                "none",\n'
            '                "disabled",\n'
            "            ):\n"
            "                return False\n"
            '            if "enable_thinking" in ctk and ctk["enable_thinking"] is not None:\n'
            '                return ctk["enable_thinking"] is not False\n'
            '            if "thinking" in ctk and ctk["thinking"] is not None:\n'
            '                tv = ctk["thinking"]\n'
            "                if isinstance(tv, bool):\n"
            "                    return tv\n"
            "                if isinstance(tv, dict):\n"
            '                    t_type = str(tv.get("type", "")).strip().lower()\n'
            '                    if t_type == "disabled" or tv.get("enabled") is False:\n'
            "                        return False\n"
            '                    if t_type == "enabled" or tv.get("enabled") is True:\n'
            "                        return True\n\n"
            '        if self.reasoning_parser == "iquest_q1":\n'
        ),
    ),
)


def _backup_once(path: Path) -> None:
    if not path.is_file():
        return
    bak = path.with_name(path.name + ".bak_pre_qwen4_ctk")
    if not bak.exists():
        shutil.copy2(path, bak)


def apply_or_check(
    sglang_root: Path,
    check_only: bool = False,
    allow_missing_target: bool = False,
) -> int:
    """Apply or verify Qwen4 serving_chat compatibility edits against ``sglang_root``."""
    fpath = sglang_root / TARGET_REL
    if not fpath.is_file():
        if allow_missing_target:
            print("[skip] qwen4_serving_chat (serving_chat.py absent)")
            return 0
        print(f"[FAIL] qwen4_serving_chat: missing file {fpath}", file=sys.stderr)
        return 1

    ok = True
    for p in PATCHES:
        text = fpath.read_text(encoding="utf-8")
        if p.marker in text:
            print(f"[skip] {p.name}")
            continue
        if allow_missing_target and p.absent_guard not in text:
            print(f"[skip] {p.name} (target anchor absent)")
            continue

        matched_old: str | None = None
        for variant in p.old_variants:
            if text.count(variant) == 1:
                matched_old = variant
                break

        if matched_old is None:
            print(
                f"[FAIL] {p.name}: expected 1 anchor in {fpath}",
                file=sys.stderr,
            )
            ok = False
            continue

        if check_only:
            print(f"[pend] {p.name} ({TARGET_REL.as_posix()})")
            ok = False
            continue

        _backup_once(fpath)
        fpath.write_text(text.replace(matched_old, p.new, 1), encoding="utf-8")
        print(f"[ ok ] {p.name}")

    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Idempotent Qwen4 thinking/reasoning_effort patcher for serving_chat.py."
    )
    ap.add_argument(
        "--sglang-root",
        type=Path,
        required=True,
        help="Path to sglang/python/sglang directory",
    )
    ap.add_argument("--check", action="store_true", help="Check status without modifying files")
    ap.add_argument(
        "--allow-missing-target",
        action="store_true",
        help="Skip cleanly if target tree lacks serving_chat.py or target anchors",
    )
    args = ap.parse_args(argv)
    return apply_or_check(
        args.sglang_root.expanduser().resolve(),
        check_only=args.check,
        allow_missing_target=args.allow_missing_target,
    )


if __name__ == "__main__":
    raise SystemExit(main())
