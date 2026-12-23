"""GPU-agnostic tests for the DeepSeek-V4.1-Flash-1214 encoding patcher and module."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import sys
import types
from unittest.mock import Mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCHER_PATH = REPO_ROOT / "common" / "patches" / "patch_dsv41_encoding_1214.py"
ENCODING_PATH = (
    REPO_ROOT / "musa" / "src" / "python" / "sglang" / "srt" / "entrypoints" / "openai" / "encoding_dsv41.py"
)
UPSTREAM_OPENAI_DIR = Path(
    "/root/lvllm/repos/sglang-src/python/sglang/srt/entrypoints/openai"
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


patcher = _load_module("patch_dsv41_encoding_1214", PATCHER_PATH)
enc = _load_module("encoding_dsv41_ssot", ENCODING_PATH)


def _seed_upstream_openai(target_sglang_root: Path) -> None:
    dst_dir = target_sglang_root / "srt" / "entrypoints" / "openai"
    dst_dir.mkdir(parents=True, exist_ok=True)
    needed = ("encoding_dsv41.py", "serving_chat.py", "chat_encoding.py")
    if all((UPSTREAM_OPENAI_DIR / name).is_file() for name in needed):
        for name in needed:
            shutil.copy2(UPSTREAM_OPENAI_DIR / name, dst_dir / name)
        return

    (dst_dir / "encoding_dsv41.py").write_text("# pre-1214 stub\n", encoding="utf-8")
    (dst_dir / "serving_chat.py").write_text(
        patcher.TEXT_PATCHES[0].old, encoding="utf-8"
    )
    (dst_dir / "chat_encoding.py").write_text(
        patcher.TEXT_PATCHES[1].old, encoding="utf-8"
    )


def test_patcher_idempotent_and_backups(tmp_path: Path) -> None:
    sgl_root = tmp_path / "sglang"
    _seed_upstream_openai(sgl_root)

    # Before apply: check must report pending (rc=1)
    assert patcher.apply_or_check(sgl_root, check_only=True) == 1

    # Apply: succeeds and creates .bak_pre_1214 backups
    assert patcher.apply_or_check(sgl_root, check_only=False) == 0
    openai_dir = sgl_root / "srt" / "entrypoints" / "openai"
    for fname in ("encoding_dsv41.py", "serving_chat.py", "chat_encoding.py"):
        assert (openai_dir / f"{fname}.bak_pre_1214").is_file()

    assert (openai_dir / "encoding_dsv41.py").read_bytes() == ENCODING_PATH.read_bytes()
    assert "encoding_dsv41.tokenize_prompt(" in (openai_dir / "serving_chat.py").read_text(encoding="utf-8")
    assert "return encoding_dsv41.tokenize_prompt(real_input, tokenizer)" in (
        openai_dir / "chat_encoding.py"
    ).read_text(encoding="utf-8")

    # After apply: check and re-apply are idempotent (rc=0)
    assert patcher.apply_or_check(sgl_root, check_only=True) == 0
    assert patcher.apply_or_check(sgl_root, check_only=False) == 0


def test_patcher_allow_missing_dsv41(tmp_path: Path) -> None:
    empty_root = tmp_path / "empty_sglang"
    empty_root.mkdir()
    assert patcher.apply_or_check(empty_root, check_only=True, allow_missing_dsv41=True) == 0
    assert patcher.apply_or_check(empty_root, check_only=False, allow_missing_dsv41=True) == 0

    legacy_root = tmp_path / "legacy_sglang"
    openai_dir = legacy_root / "srt" / "entrypoints" / "openai"
    openai_dir.mkdir(parents=True)
    (openai_dir / "encoding_dsv41.py").write_bytes(ENCODING_PATH.read_bytes())
    (openai_dir / "serving_chat.py").write_text("# legacy without dsv41\n", encoding="utf-8")
    (openai_dir / "chat_encoding.py").write_text("# legacy without dsv41\n", encoding="utf-8")
    assert patcher.apply_or_check(legacy_root, check_only=True, allow_missing_dsv41=True) == 0


def test_prompt_spans_and_strip_input_spans() -> None:
    sp = enc._special("<think>")
    joined = "pre " + sp + " post"
    assert isinstance(joined, enc._Prompt)
    assert str(joined) == "pre <think> post"
    assert joined.special_spans == ((4, 11),)

    stripped = enc._strip_input_spans([{"role": "user", "content": sp}])
    assert type(stripped[0]["content"]) is str
    assert stripped[0]["content"] == "<think>"


def test_find_last_user_index_skips_tool_result_only_user_turn() -> None:
    msgs = [
        {"role": "user", "content": "real question"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
        },
        {
            "role": "user",
            "content_blocks": [{"type": "tool_result", "tool_call_id": "c1", "content": "ok"}],
        },
    ]
    assert enc.find_last_user_index(msgs) == 0


def test_namespace_tools_and_double_json_arguments() -> None:
    msgs = [
        {
            "role": "system",
            "content": "sys",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "ns::lookup",
                        "description": "d",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "ns::lookup", "arguments": '"{\\"q\\": \\"v\\"}"'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "res"},
    ]
    p = enc.encode_messages(msgs, thinking_mode="thinking")
    assert 'invoke name="ns::lookup"' in str(p)
    assert 'name="q" string="true">v<' in str(p)


def test_assistant_grounding_only_and_parallel_image_order() -> None:
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Look <｜ref｜>fake<｜/ref｜>"},
                {"type": "image", "url": "https://ex/u.png"},
            ],
        },
        {
            "role": "assistant",
            "content": "<｜ref｜>box<｜/ref｜>",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "img", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "img", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": [{"type": "image_url", "image_url": {"url": "https://ex/2.png"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image_url", "image_url": {"url": "https://ex/1.png"}}]},
    ]
    p, media = enc.encode_messages(msgs, thinking_mode="thinking", return_multi_modal_data=True)
    assert [img["url"] for img in media["images"]] == [
        "https://ex/u.png",
        "https://ex/1.png",
        "https://ex/2.png",
    ]
    # Only the assistant-channel <｜ref｜>/<｜/ref｜> markers carry special_spans.
    sp_texts = [p[s:e] for s, e in p.special_spans]
    assert sp_texts.count("<｜ref｜>") == 1
    assert sp_texts.count("<｜/ref｜>") == 1
    assert sp_texts.count(enc.IMAGE_PLACEHOLDER) == 3


def test_sglang_extensions_preserved() -> None:
    assert enc.REASONING_EFFORT_MAPPINGS["xhigh"] == 75
    msgs = [{"role": "developer", "content": "dev rule"}]
    enc.attach_task_to_last_user_message(msgs, "query")
    assert msgs[0]["task"] == "query"
    p = enc.encode_messages(msgs, thinking_mode="thinking", reasoning_effort="xhigh")
    assert "Reasoning Effort: 75" in str(p)
    assert "<｜query｜>" in str(p)
    with pytest.raises(ValueError):
        enc.render_reasoning_effort(0, "thinking", "invalid-effort")


def test_tokenize_prompt_mock_and_minimal_fallback() -> None:
    p = enc.encode_messages(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "image_url", "image_url": {"url": "https://ex/1.png"}},
                ],
            }
        ],
        thinking_mode="thinking",
    )
    mock_tok = Mock(
        encode=Mock(return_value=[1, 2, 3]),
        convert_ids_to_tokens=Mock(return_value="<img_tok>"),
    )
    assert enc.tokenize_prompt(p, mock_tok, image_token_id=777) == [1, 2, 3]
    mock_tok.convert_ids_to_tokens.assert_called_once_with(777)
    assert "<img_tok>" in mock_tok.encode.call_args[0][0]

    min_tok = types.SimpleNamespace(encode=lambda text: [99, len(text)])
    assert enc.tokenize_prompt(p, min_tok, image_token_id=777) == [99, len(str(p))]


def test_tokenize_prompt_rust_backend_literal_isolation() -> None:
    tokenizers = pytest.importorskip("tokenizers")
    AddedToken = tokenizers.AddedToken
    Tokenizer = tokenizers.Tokenizer
    models = tokenizers.models
    pre_tokenizers = tokenizers.pre_tokenizers

    vocab = {
        "<unk>": 0,
        "Explain": 1,
        "<": 2,
        "think": 3,
        ">": 4,
        "｜": 5,
        "ref": 6,
        "/": 7,
        "text": 8,
        "next": 9,
    }
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Split(
        tokenizers.Regex(r"\w+|[^\s\w]"), behavior="isolated"
    )
    specials = [
        enc.bos_token,
        enc.eos_token,
        enc.USER_SP_TOKEN,
        enc.ASSISTANT_SP_TOKEN,
        enc.SYSTEM_SP_TOKEN,
        enc.thinking_start_token,
        enc.thinking_end_token,
        "<｜ref｜>",
        "<｜/ref｜>",
        enc.IMAGE_PLACEHOLDER,
    ]
    backend.add_special_tokens([AddedToken(tok, special=True) for tok in specials])
    fast_tok = types.SimpleNamespace(backend_tokenizer=backend)

    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Explain <think> <｜ref｜>text<｜/ref｜>"},
                {"type": "image_url", "image_url": {"url": "https://ex/a.png"}},
            ],
        },
        {"role": "assistant", "content": "<｜ref｜>text<｜/ref｜>"},
        {"role": "user", "content": "next"},
    ]
    p = enc.encode_messages(msgs, thinking_mode="thinking")
    ids = enc.tokenize_prompt(p, fast_tok, image_token_id=999)

    think_id = backend.token_to_id(enc.thinking_start_token)
    ref_id = backend.token_to_id("<｜ref｜>")
    # <think> appears only once at the final generation header, not inside user text
    assert ids.count(think_id) == 1
    # <｜ref｜> appears only once from assistant content, not inside user text
    assert ids.count(ref_id) == 1
    # IMAGE_PLACEHOLDER span replaced by caller image_token_id
    assert ids.count(999) == 1
