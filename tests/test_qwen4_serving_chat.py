"""GPU-agnostic tests for common/patches/patch_qwen4_serving_chat.py."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import shutil
import sys
import textwrap
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCHER_PATH = REPO_ROOT / "common" / "patches" / "patch_qwen4_serving_chat.py"
UPSTREAM_SERVING_CHAT = Path(
    "/root/lvllm/repos/sglang-src/python/sglang/srt/entrypoints/openai/serving_chat.py"
)


def _load_patcher():
    spec = importlib.util.spec_from_file_location("patch_qwen4_serving_chat", PATCHER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


patcher = _load_patcher()


def _seed_serving_chat(sgl_root: Path, legacy_call: bool = False) -> Path:
    dst = sgl_root / "srt" / "entrypoints" / "openai" / "serving_chat.py"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if UPSTREAM_SERVING_CHAT.is_file() and not legacy_call:
        shutil.copy2(UPSTREAM_SERVING_CHAT, dst)
        return dst

    sanitize_def = ""
    call_line = ""
    reasoning_extra = ""
    if legacy_call:
        sanitize_def = (
            "    def _sanitize_qwen4_template_kwargs(\n"
            "        self, template_kwargs: Dict[str, Any]\n"
            "    ) -> Dict[str, Any]:\n"
            "        return template_kwargs\n\n"
        )
        call_line = "        template_kwargs = self._sanitize_qwen4_template_kwargs(template_kwargs)\n"
        reasoning_extra = (
            '        if (\n'
            '            getattr(type(self.tokenizer_manager.tokenizer), "__name__", "")\n'
            '            == "Qwen4Tokenizer"\n'
            "        ):\n"
            "            effort = request.reasoning_effort\n"
            "            return True\n\n"
        )

    synthetic = (
        "from typing import Any, Dict, List, Optional\n\n"
        "class OpenAIServingChat:\n"
        "    def _process_messages(self):\n"
        "        return MessageProcessingResult(\n"
        "            stop=stop,\n"
        "        )\n\n"
        f"{sanitize_def}"
        "    def _render_and_encode_chat_template(\n"
        "        self,\n"
        "        messages: List[Dict[str, Any]],\n"
        "        *,\n"
        "        tools: Optional[List[Dict]],\n"
        "        template_kwargs: Dict[str, Any],\n"
        "        encode_kwargs: Dict[str, Any],\n"
        "        use_cache: bool,\n"
        "    ) -> tuple[List[int], Optional[str]]:\n"
        f"{call_line}"
        "        cache_key = None\n"
        "        return [], None\n\n"
        "    def _get_reasoning_from_request(self, request) -> bool:\n"
        "        if not self.reasoning_parser:\n"
        "            return False\n\n"
        f"{reasoning_extra}"
        '        if self.reasoning_parser == "iquest_q1":\n'
        "            return IQuestQ1ReasoningDetector.thinking_enabled(\n"
        "                request.chat_template_kwargs or {}\n"
        "            )\n"
    )
    dst.write_text(synthetic, encoding="utf-8")
    return dst


def _compile_serving_chat_methods(patched_file: Path) -> Any:
    src = patched_file.read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "OpenAIServingChat"
    )
    wanted = {"_sanitize_qwen4_template_kwargs", "_get_reasoning_from_request"}
    method_sources = []
    for item in cls_node.body:
        if isinstance(item, ast.FunctionDef) and item.name in wanted:
            seg = ast.get_source_segment(src, item)
            assert seg is not None
            method_sources.append(textwrap.dedent(seg))

    class _DummyIQuest:
        @staticmethod
        def thinking_enabled(ctk: Dict[str, Any]) -> bool:
            return bool(ctk.get("iquest_on"))

    ns: Dict[str, Any] = {
        "Any": Any,
        "Dict": Dict,
        "List": List,
        "Optional": Optional,
        "ChatCompletionRequest": Any,
        "IQuestQ1ReasoningDetector": _DummyIQuest,
    }
    class_code = "class OpenAIServingChat:\n" + textwrap.indent("\n\n".join(method_sources), "    ")
    exec(compile(class_code, str(patched_file), "exec"), ns)
    return ns["OpenAIServingChat"]


def test_patcher_idempotent_and_backups(tmp_path: Path) -> None:
    sgl_root = tmp_path / "sglang"
    target = _seed_serving_chat(sgl_root, legacy_call=False)

    assert patcher.apply_or_check(sgl_root, check_only=True) == 1
    assert patcher.apply_or_check(sgl_root, check_only=False) == 0
    assert (target.with_name("serving_chat.py.bak_pre_qwen4_ctk")).is_file()

    text = target.read_text(encoding="utf-8")
    assert "def _sanitize_qwen4_template_kwargs(" in text
    assert "OpenAIServingChat._sanitize_qwen4_template_kwargs(\n            self, template_kwargs\n        )" in text
    assert '== "Qwen4Tokenizer"' in text

    assert patcher.apply_or_check(sgl_root, check_only=True) == 0
    assert patcher.apply_or_check(sgl_root, check_only=False) == 0


def test_legacy_self_call_upgrade(tmp_path: Path) -> None:
    sgl_root = tmp_path / "sglang"
    target = _seed_serving_chat(sgl_root, legacy_call=True)

    assert patcher.apply_or_check(sgl_root, check_only=True) == 1
    assert patcher.apply_or_check(sgl_root, check_only=False) == 0
    text = target.read_text(encoding="utf-8")
    assert "self._sanitize_qwen4_template_kwargs(" not in text
    assert "OpenAIServingChat._sanitize_qwen4_template_kwargs(\n            self, template_kwargs\n        )" in text
    assert patcher.apply_or_check(sgl_root, check_only=True) == 0


def test_allow_missing_target_skips_cleanly(tmp_path: Path) -> None:
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    assert patcher.apply_or_check(empty_root, check_only=True, allow_missing_target=True) == 0
    assert patcher.apply_or_check(empty_root, check_only=False, allow_missing_target=True) == 0

    legacy_root = tmp_path / "legacy"
    dst = legacy_root / "srt" / "entrypoints" / "openai" / "serving_chat.py"
    dst.parent.mkdir(parents=True)
    dst.write_text("# legacy serving_chat without expected methods\n", encoding="utf-8")
    assert patcher.apply_or_check(legacy_root, check_only=True, allow_missing_target=True) == 0


def test_qwen4_sanitize_and_reasoning_behavior(tmp_path: Path) -> None:
    sgl_root = tmp_path / "sglang"
    target = _seed_serving_chat(sgl_root, legacy_call=False)
    assert patcher.apply_or_check(sgl_root, check_only=False) == 0

    ServingChat = _compile_serving_chat_methods(target)

    class OtherTokenizer:
        pass

    class Qwen4Tokenizer:
        pass

    # Non-Qwen4 passthrough + SimpleNamespace stub support (matches test_chat_prompt_round_trip.py)
    stub_other = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(tokenizer=OtherTokenizer())
    )
    raw = {"thinking": True, "custom_key": 123}
    assert ServingChat._sanitize_qwen4_template_kwargs(stub_other, raw) is raw

    qwen_srv = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(tokenizer=Qwen4Tokenizer()),
        reasoning_parser="qwen3",
    )
    qwen_srv._sanitize_qwen4_template_kwargs = lambda kw: ServingChat._sanitize_qwen4_template_kwargs(
        qwen_srv, kw
    )
    qwen_srv._get_reasoning_from_request = lambda req: ServingChat._get_reasoning_from_request(
        qwen_srv, req
    )

    assert qwen_srv._sanitize_qwen4_template_kwargs(
        {"thinking": True, "clear_thinking": True, "bogus": "drop"}
    ) == {"enable_thinking": True, "preserve_thinking": False}

    assert qwen_srv._sanitize_qwen4_template_kwargs(
        {"thinking": {"type": "disabled"}, "clear_thinking": False}
    ) == {"enable_thinking": False, "preserve_thinking": True}

    assert qwen_srv._sanitize_qwen4_template_kwargs(
        {"thinking": {"enabled": False}, "reasoning_effort": "xhigh"}
    ) == {"enable_thinking": False, "reasoning_effort": "off"}

    for effort_in, effort_out in (
        ("none", "off"),
        ("off", "off"),
        ("disabled", "off"),
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("mid", "high"),
        ("default", "high"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "xhigh"),
        (0, "off"),
        (0.2, "low"),
        (0.5, "high"),
        (1.0, "xhigh"),
    ):
        res = qwen_srv._sanitize_qwen4_template_kwargs(
            {"reasoning_effort": effort_in, "padding": True}
        )
        assert res["reasoning_effort"] == effort_out
        assert res["padding"] is True

    # effort=off overrides enable_thinking=True
    assert qwen_srv._sanitize_qwen4_template_kwargs(
        {"reasoning_effort": "off", "enable_thinking": True}
    ) == {"reasoning_effort": "off", "enable_thinking": False}

    # _get_reasoning_from_request checks
    assert (
        qwen_srv._get_reasoning_from_request(
            SimpleNamespace(reasoning_effort="off", chat_template_kwargs={"thinking": True})
        )
        is False
    )
    assert (
        qwen_srv._get_reasoning_from_request(
            SimpleNamespace(reasoning_effort=0, chat_template_kwargs={"enable_thinking": True})
        )
        is False
    )
    assert (
        qwen_srv._get_reasoning_from_request(
            SimpleNamespace(reasoning_effort=None, chat_template_kwargs={"reasoning_effort": "disabled"})
        )
        is False
    )
    assert (
        qwen_srv._get_reasoning_from_request(
            SimpleNamespace(reasoning_effort=None, chat_template_kwargs={"enable_thinking": False})
        )
        is False
    )
    assert (
        qwen_srv._get_reasoning_from_request(
            SimpleNamespace(reasoning_effort=None, chat_template_kwargs={"enable_thinking": True})
        )
        is True
    )
    assert (
        qwen_srv._get_reasoning_from_request(
            SimpleNamespace(reasoning_effort=None, chat_template_kwargs={"thinking": False})
        )
        is False
    )
    assert (
        qwen_srv._get_reasoning_from_request(
            SimpleNamespace(reasoning_effort=None, chat_template_kwargs={"thinking": {"type": "disabled"}})
        )
        is False
    )
    assert (
        qwen_srv._get_reasoning_from_request(
            SimpleNamespace(reasoning_effort=None, chat_template_kwargs={"thinking": {"type": "enabled"}})
        )
        is True
    )
