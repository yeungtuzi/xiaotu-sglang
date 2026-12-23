#!/usr/bin/env python3
"""gateway.py —— 双上游安全混合前置网关（虚拟 key 鉴权 + 计量 + GPU0 辅助路由）。

路由策略（Safe Hybrid）：
  * 主上游（primary，默认 :8700 / DeepSeek-V4.1-Flash）：默认纯透传，零改动字节级转发；
    多轮对话、Tool-Use / Function Calling、复杂编码与推理始终保留在主上游（保护 prefix cache 与精度）。
  * 辅助上游（aux，默认 :8701 / Qwen4-35B-A3B on GPU0）：100% 显存常驻，独立不抢 CPU；
    负责：
      1) 显式指定模型或别名（Qwen4-35B-A3B / qwen4 / fast / compact / aux）的请求；
      2) model="auto" 或 Header X-Route-Mode: auto 下经白名单护栏判定的轻量任务
         （JSON 结构化抽取、短文本分类/打标/翻译/标题、/v1/completions 短补全、短单轮问答）；
      3) 主服务请求中可明确识别的“会话压缩 / 上下文摘要”提示词（auto_compact，可通过
         /admin/routing 实时开关，且对强制 tool_choice 与超长上下文自动保护回退）。
  * 显式 Header 覆盖：X-Route-Target: primary 或 aux 可强制指定上游。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import sqlite3
import sys
import time
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

# ── 环境配置 ─────────────────────────────────────────────────────────────
UPSTREAM = os.environ.get("UPSTREAM_BASE", "http://127.0.0.1:8700").rstrip("/")
UPSTREAM_KEY = os.environ.get("VLLM_API_KEY", "")
PRIMARY_MODEL = os.environ.get("PRIMARY_MODEL", "DeepSeek-V4.1-Flash").strip()
PRIMARY_ALIASES = {
    s.strip().lower()
    for s in os.environ.get(
        "PRIMARY_ALIASES", "deepseek-v41,ds41f,primary,heavy"
    ).split(",")
    if s.strip()
} | {PRIMARY_MODEL.lower()}

AUX_UPSTREAM = os.environ.get("AUX_UPSTREAM_BASE", "http://127.0.0.1:8701").rstrip("/")
AUX_KEY = os.environ.get("AUX_API_KEY", "") or UPSTREAM_KEY
AUX_MODEL = os.environ.get("AUX_MODEL", "Qwen4-35B-A3B").strip()
AUX_ALIASES = {
    s.strip().lower()
    for s in os.environ.get(
        "AUX_ALIASES",
        "qwen4-35b-a3b-nvfp4,qwen4-35b-a3b,qwen4,fast,compact,aux",
    ).split(",")
    if s.strip()
} | {AUX_MODEL.lower()}
AUX_FAST_ALIASES = {"fast", "compact"}

AUX_MAX_CONTEXT_TOKENS = int(os.environ.get("AUX_MAX_CONTEXT_TOKENS", "245760"))
AUX_FAST_DISABLE_THINKING = os.environ.get("AUX_FAST_DISABLE_THINKING", "1") == "1"
DEFAULT_AUTO_DIVERT_COMPACT = os.environ.get("AUTO_DIVERT_COMPACT", "1") == "1"
DEFAULT_AUTO_MODE_ENABLED = os.environ.get("AUTO_MODE_ENABLED", "1") == "1"

MASTER_KEY = os.environ.get("GATEWAY_MASTER_KEY", "")
DB_PATH = os.environ.get("GATEWAY_DB", "/home/user/lvllm/gateway/gateway.db")
INJECT_USAGE = os.environ.get("INJECT_STREAM_USAGE", "0") == "1"
ENABLE_ADMIN_UI = os.environ.get("GATEWAY_ENABLE_ADMIN_UI", "0") == "1"

# 仅放行标准 OpenAI 推理代理端点（GET /v1/models 与 GET /v1/models/{model_id} 由专用路由处理）
ALLOWED_PROXY_ENDPOINTS: dict[str, frozenset[str]] = {
    "/v1/chat/completions": frozenset({"POST"}),
    "/v1/completions": frozenset({"POST"}),
    "/v1/responses": frozenset({"POST"}),
    "/v1/embeddings": frozenset({"POST"}),
}

_sec_logger = logging.getLogger("gateway.security")
if not _sec_logger.handlers:
    _sec_handler = logging.StreamHandler(sys.stderr)
    _sec_handler.setFormatter(
        logging.Formatter("%(asctime)s [SECURITY] %(message)s", "%Y-%m-%d %H:%M:%S")
    )
    _sec_logger.addHandler(_sec_handler)
    _sec_logger.setLevel(logging.WARNING)
    _sec_logger.propagate = False


def _sanitize_log(s: str, max_len: int = 160) -> str:
    cleaned = "".join(" " if (ord(c) < 0x20 or ord(c) == 0x7F) else c for c in s)
    return cleaned[:max_len]


def _log_sec(event: str, request: Request, detail: str = "") -> None:
    raw_bytes = request.scope.get("raw_path")
    raw_path = (
        raw_bytes.decode("latin-1")
        if isinstance(raw_bytes, (bytes, bytearray))
        else (request.url.path or "")
    )
    client_host = request.client.host if request.client else "-"
    msg = (
        f"event={event} method={_sanitize_log(request.method, 16)} "
        f"path={_sanitize_log(raw_path)} client={_sanitize_log(client_host, 64)}"
    )
    if detail:
        msg += f" detail={_sanitize_log(detail, 80)}"
    _sec_logger.warning(msg)


def _is_unsafe_path(raw_path: str, decoded_path: str) -> str | None:
    if raw_path and not raw_path.startswith("/"):
        return "missing_leading_slash"
    if "//" in raw_path or "//" in decoded_path:
        return "double_slash"
    if "\\" in raw_path or "\\" in decoded_path:
        return "backslash"
    raw_l = raw_path.lower()
    for bad in ("%2e", "%2f", "%5c", "%00"):
        if bad in raw_l:
            return f"encoded_{bad[1:]}"
    for p in (raw_path, decoded_path):
        if any(ord(c) < 0x20 or ord(c) == 0x7F for c in p):
            return "control_char"
        if any(seg in (".", "..") for seg in p.split("/")):
            return "dot_segment"
    return None


def _assert_safe_upstream_request(
    client: httpx.AsyncClient, req: httpx.Request, expected_path: str
) -> None:
    base = client.base_url
    if (
        req.url.scheme != base.scheme
        or req.url.host != base.host
        or req.url.port != base.port
        or req.url.path != expected_path
    ):
        raise HTTPException(status_code=400, detail="upstream URL mismatch")

HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "accept-encoding",
}

GATEWAY_RESP_HEADERS = (
    "x-gateway-upstream",
    "x-gateway-model",
    "x-gateway-route-reason",
)

ROUTABLE_PATH_SUFFIXES = ("/chat/completions", "/completions", "/responses")

_primary_client: httpx.AsyncClient | None = None
_aux_client: httpx.AsyncClient | None = None
_aux_health_ts: float = 0.0
_aux_health_ok: bool = False
_auto_divert_compact: bool = DEFAULT_AUTO_DIVERT_COMPACT
_auto_mode_enabled: bool = DEFAULT_AUTO_MODE_ENABLED


# ── 存储 ─────────────────────────────────────────────────────────────────
def db() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    c = sqlite3.connect(DB_PATH, timeout=10)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA synchronous=NORMAL")
    return c


def init_db() -> None:
    global _auto_divert_compact, _auto_mode_enabled
    with closing(db()) as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS keys(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              key_hash TEXT UNIQUE NOT NULL,
              alias TEXT NOT NULL DEFAULT '',
              created_at REAL NOT NULL,
              revoked INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS usage(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              key_id INTEGER NOT NULL,
              ts REAL NOT NULL,
              path TEXT NOT NULL,
              model TEXT,
              prompt_tokens INTEGER NOT NULL DEFAULT 0,
              completion_tokens INTEGER NOT NULL DEFAULT 0,
              cached_tokens INTEGER NOT NULL DEFAULT 0,
              status INTEGER NOT NULL DEFAULT 0,
              latency_ms INTEGER NOT NULL DEFAULT 0,
              usage_missing INTEGER NOT NULL DEFAULT 0,
              route_target TEXT DEFAULT 'primary',
              route_reason TEXT DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_usage_key_ts ON usage(key_id, ts);
            CREATE TABLE IF NOT EXISTS config(
              k TEXT PRIMARY KEY,
              v TEXT NOT NULL
            );
            """
        )
        cols = {r[1] for r in c.execute("PRAGMA table_info(usage)").fetchall()}
        if "route_target" not in cols:
            c.execute("ALTER TABLE usage ADD COLUMN route_target TEXT DEFAULT 'primary'")
        if "route_reason" not in cols:
            c.execute("ALTER TABLE usage ADD COLUMN route_reason TEXT DEFAULT ''")

        cfg_rows = dict(c.execute("SELECT k, v FROM config").fetchall())
        if "auto_divert_compact" in cfg_rows:
            _auto_divert_compact = cfg_rows["auto_divert_compact"] == "1"
        else:
            _auto_divert_compact = DEFAULT_AUTO_DIVERT_COMPACT
            c.execute(
                "INSERT OR IGNORE INTO config(k, v) VALUES(?, ?)",
                ("auto_divert_compact", "1" if _auto_divert_compact else "0"),
            )
        if "auto_mode_enabled" in cfg_rows:
            _auto_mode_enabled = cfg_rows["auto_mode_enabled"] == "1"
        else:
            _auto_mode_enabled = DEFAULT_AUTO_MODE_ENABLED
            c.execute(
                "INSERT OR IGNORE INTO config(k, v) VALUES(?, ?)",
                ("auto_mode_enabled", "1" if _auto_mode_enabled else "0"),
            )
        c.commit()


def set_runtime_config(
    auto_divert_compact: bool | None = None, auto_mode_enabled: bool | None = None
) -> None:
    global _auto_divert_compact, _auto_mode_enabled
    with closing(db()) as c:
        if auto_divert_compact is not None:
            _auto_divert_compact = bool(auto_divert_compact)
            c.execute(
                "INSERT OR REPLACE INTO config(k, v) VALUES(?, ?)",
                ("auto_divert_compact", "1" if _auto_divert_compact else "0"),
            )
        if auto_mode_enabled is not None:
            _auto_mode_enabled = bool(auto_mode_enabled)
            c.execute(
                "INSERT OR REPLACE INTO config(k, v) VALUES(?, ?)",
                ("auto_mode_enabled", "1" if _auto_mode_enabled else "0"),
            )
        c.commit()


def h(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def key_id_for(token: str) -> int | None:
    with closing(db()) as c:
        row = c.execute(
            "SELECT id FROM keys WHERE key_hash=? AND revoked=0", (h(token),)
        ).fetchone()
    return int(row[0]) if row else None


def record(
    key_id: int,
    path: str,
    model: str | None,
    u: dict | None,
    status: int,
    ms: int,
    route_target: str = "primary",
    route_reason: str = "",
) -> None:
    pt = int((u or {}).get("prompt_tokens") or 0)
    ct = int((u or {}).get("completion_tokens") or 0)
    cached = 0
    try:
        cached = int(
            ((u or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        )
    except Exception:  # noqa: BLE001
        cached = 0
    with closing(db()) as c:
        c.execute(
            "INSERT INTO usage(key_id,ts,path,model,prompt_tokens,completion_tokens,"
            "cached_tokens,status,latency_ms,usage_missing,route_target,route_reason)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                key_id,
                time.time(),
                path,
                model,
                pt,
                ct,
                cached,
                status,
                ms,
                0 if u else 1,
                route_target,
                route_reason,
            ),
        )
        c.commit()


# ── 鉴权与请求头 ──────────────────────────────────────────────────────────
def bearer(request: Request) -> str:
    a = request.headers.get("authorization") or ""
    return a[7:].strip() if a.lower().startswith("bearer ") else ""


async def body_bytes(request: Request) -> bytes:
    return await request.body()


def upstream_headers(request: Request, api_key: str) -> dict[str, str]:
    hd: dict[str, str] = {}
    for k, v in request.headers.items():
        kl = k.lower()
        if kl in HOP or kl == "authorization":
            continue
        hd[k] = v
    hd["Accept-Encoding"] = "identity"
    if api_key:
        hd["Authorization"] = f"Bearer {api_key}"
    return hd


def err(status: int, msg: str, code: str = "invalid_api_key") -> JSONResponse:
    return JSONResponse(
        {"error": {"message": msg, "type": code, "code": code}}, status_code=status
    )


# ── usage 与模型名抽取 ────────────────────────────────────────────────────
def parse_usage(payload: bytes) -> dict | None:
    if not payload:
        return None
    try:
        d = json.loads(payload)
        u = d.get("usage")
        if isinstance(u, dict):
            return u
    except Exception:  # noqa: BLE001
        pass
    found = None
    for line in payload.split(b"\n"):
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            continue
        try:
            j = json.loads(data)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(j.get("usage"), dict):
            found = j["usage"]
    return found


def parse_model_from_sse(payload: bytes) -> str | None:
    if not payload:
        return None
    for line in payload.split(b"\n"):
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            continue
        try:
            m = json.loads(data).get("model")
            if isinstance(m, str) and m:
                return m
        except Exception:  # noqa: BLE001
            continue
    return None


# ── 上游路由启发式（Safe Hybrid） ─────────────────────────────────────────
_COMPACT_RE = re.compile(
    "|".join(
        [
            r"your task is to create a detailed summary of the conversation",
            r"create a detailed summary of (?:the )?(?:conversation|chat|session|messages)",
            r"summarize the conversation so far",
            r"summarize (?:all of )?(?:the )?(?:entire |previous |preceding |above |prior )?(?:conversation|chat history|session|messages|context)",
            r"compact (?:the )?(?:conversation|context|chat history|session)",
            r"(?:conversation|context|session) compaction",
            r"provide a concise summary of (?:the )?(?:conversation|session|context|work so far)",
            r"<summary>[\s\S]{0,600}(?:primary request|technical concepts|errors and fixes|pending tasks|current work)",
            r"会话压缩|上下文压缩|对话压缩",
            r"(?:压缩|整理|归纳)(?:以上|上述|当前|之前|历史|全部|所有)*(?:的)?(?:对话(?:历史)?|会话(?:历史)?|上下文|聊天记录)",
            r"(?:总结|概括)(?:以上|上述|当前|之前|历史|全部|所有)+(?:的)?(?:对话(?:历史)?|会话(?:历史)?|讨论|聊天记录)",
            r"生成(?:完整|精简|结构化)?(?:的)?(?:会话|对话|上下文)摘要",
            r"分段摘要|分块摘要",
        ]
    ),
    re.IGNORECASE,
)

_LIGHT_INTENT_RE = re.compile(
    "|".join(
        [
            r"\b(?:classify|classification|categorize|sentiment|tagging|tag this|label this|intent detection|named entity|extract (?:the )?(?:fields|entities|json|key)|translate|translation|summarize|summary|tl;?dr|title for|generate (?:a )?title|autocomplete|fill in the middle)\b",
            r"分类|情感分析|打标签|实体抽取|字段提取|结构化提取|信息抽取|抽取(?:成)?\s*json|输出\s*json|翻译(?:成|为)|起个标题|生成标题|摘要|总结一下|简述|自动补全|代码补全",
        ]
    ),
    re.IGNORECASE,
)


@dataclass
class PromptInfo:
    system_text: str
    last_user_head_tail: str
    total_chars: int
    msg_count: int
    has_tools: bool
    est_tokens: float


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("text")
                if isinstance(t, str):
                    parts.append(t)
        return "\n".join(parts)
    return ""


def _head_tail(s: str, limit: int = 2500) -> str:
    if len(s) <= limit * 2:
        return s
    return s[:limit] + "\n...\n" + s[-limit:]


def _inspect_payload(d: dict[str, Any], raw_len: int) -> PromptInfo:
    sys_parts: list[str] = []
    last_user = ""
    total_chars = 0
    msg_count = 0

    has_tools = bool(d.get("tools") or d.get("functions"))

    instructions = d.get("instructions")
    if isinstance(instructions, str) and instructions:
        sys_parts.append(instructions)
        total_chars += len(instructions)

    messages = d.get("messages")
    if isinstance(messages, list):
        msg_count = len(messages)
        for m in messages:
            if not isinstance(m, dict):
                continue
            role = m.get("role", "")
            if role == "tool" or m.get("tool_calls") or m.get("function_call"):
                has_tools = True
            txt = _extract_text(m.get("content"))
            total_chars += len(txt)
            if role in ("system", "developer") and txt:
                sys_parts.append(txt[:4000])
            elif role == "user" and txt:
                last_user = txt
    elif "prompt" in d:
        msg_count = 1
        p = d.get("prompt")
        if isinstance(p, str):
            total_chars = len(p)
            last_user = p
        elif isinstance(p, list):
            txt = "\n".join(str(x) for x in p)
            total_chars = len(txt)
            last_user = txt
    elif "input" in d:
        inp = d.get("input")
        if isinstance(inp, str):
            msg_count = 1
            total_chars = len(inp)
            last_user = inp
        elif isinstance(inp, list):
            msg_count = len(inp)
            for item in inp:
                if isinstance(item, dict):
                    role = item.get("role", "")
                    if role == "tool" or item.get("type") in (
                        "function_call",
                        "function_call_output",
                    ):
                        has_tools = True
                    txt = _extract_text(item.get("content"))
                    total_chars += len(txt)
                    if role in ("system", "developer") and txt:
                        sys_parts.append(txt[:4000])
                    elif role == "user" and txt:
                        last_user = txt
                elif isinstance(item, str):
                    total_chars += len(item)
                    last_user = item

    sys_text = "\n".join(sys_parts)[:6000]
    return PromptInfo(
        system_text=sys_text,
        last_user_head_tail=_head_tail(last_user, 2500),
        total_chars=total_chars,
        msg_count=msg_count,
        has_tools=has_tools,
        est_tokens=raw_len / 2.8,
    )


def _tool_choice_forced(d: dict[str, Any]) -> bool:
    tc = d.get("tool_choice")
    if tc == "required":
        return True
    if isinstance(tc, dict) and tc.get("type") in ("function", "tool"):
        return True
    return False


def is_compaction_prompt(d: dict[str, Any], info: PromptInfo) -> bool:
    if _tool_choice_forced(d):
        return False
    if info.est_tokens > AUX_MAX_CONTEXT_TOKENS - 8192:
        return False
    probe_text = (info.system_text + "\n" + info.last_user_head_tail).strip()
    if not probe_text:
        return False
    return bool(_COMPACT_RE.search(probe_text))


def is_light_auto_task(path: str, d: dict[str, Any], info: PromptInfo) -> tuple[bool, str]:
    if info.has_tools:
        return False, "auto_primary"
    if info.msg_count > 6:
        return False, "auto_primary"
    re_eff = d.get("reasoning_effort")
    if isinstance(re_eff, str) and re_eff.strip().lower() not in ("", "off"):
        return False, "auto_primary"
    ctk = d.get("chat_template_kwargs")
    if isinstance(ctk, dict) and ctk.get("enable_thinking") is True:
        return False, "auto_primary"
    if info.est_tokens > AUX_MAX_CONTEXT_TOKENS - 8192:
        return False, "auto_primary"

    if is_compaction_prompt(d, info):
        return True, "auto_compact"

    max_tok = d.get("max_tokens") or d.get("max_completion_tokens")
    norm_path = path.rstrip("/")
    if norm_path.endswith("/completions") and not norm_path.endswith("/chat/completions"):
        if max_tok is None or int(max_tok) <= 1024:
            return True, "auto_completion"

    rf = d.get("response_format")
    if isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema"):
        return True, "auto_extract"

    if info.msg_count <= 4 and info.total_chars <= 48000:
        probe_text = (info.system_text + "\n" + info.last_user_head_tail).strip()
        if probe_text and _LIGHT_INTENT_RE.search(probe_text):
            return True, "auto_light"

    if info.msg_count <= 2 and info.total_chars <= 1500:
        if max_tok is None or int(max_tok) <= 512:
            return True, "auto_short"

    return False, "auto_primary"


@dataclass
class RouteDecision:
    target: str            # "primary" | "aux"
    reason: str
    served_model: str
    forward_body: bytes
    orig_model: str | None
    body_modified: bool


_AUX_TOP_EFFORT_MAP = {
    "none": "none",
    "off": "none",
    "disabled": "none",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "mid": "high",
    "default": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}
_AUX_CTK_EFFORT_MAP = {
    "none": "off",
    "off": "off",
    "disabled": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "mid": "high",
    "default": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}
_AUX_ALLOWED_CTK_KEYS = {"enable_thinking", "reasoning_effort", "preserve_thinking"}


def _parse_thinking_flag(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, dict):
        t = str(v.get("type", "")).strip().lower()
        if t == "enabled":
            return True
        if t == "disabled":
            return False
        if isinstance(v.get("enabled"), bool):
            return v["enabled"]
    return None


def _normalize_aux_thinking_payload(d: dict[str, Any]) -> bool:
    changed = False
    had_ctk = "chat_template_kwargs" in d
    orig_ctk = d.get("chat_template_kwargs")
    ctk: dict[str, Any] = dict(orig_ctk) if isinstance(orig_ctk, dict) else {}

    if "thinking" in d:
        top_t = _parse_thinking_flag(d.pop("thinking"))
        changed = True
        if top_t is not None:
            ctk.setdefault("enable_thinking", top_t)

    if isinstance(orig_ctk, dict):
        if "thinking" in ctk:
            tv = ctk.pop("thinking")
            changed = True
            pt = _parse_thinking_flag(tv)
            if pt is not None:
                ctk.setdefault("enable_thinking", pt)
        if "clear_thinking" in ctk:
            cv = ctk.pop("clear_thinking")
            changed = True
            if isinstance(cv, bool):
                ctk.setdefault("preserve_thinking", not cv)
        if "reasoning_effort" in ctk and isinstance(ctk["reasoning_effort"], str):
            mapped = _AUX_CTK_EFFORT_MAP.get(ctk["reasoning_effort"].strip().lower())
            if mapped is not None and mapped != ctk["reasoning_effort"]:
                ctk["reasoning_effort"] = mapped
                changed = True
        filtered = {k: v for k, v in ctk.items() if k in _AUX_ALLOWED_CTK_KEYS}
        if len(filtered) != len(ctk):
            ctk = filtered
            changed = True

    if "reasoning_effort" in d and isinstance(d["reasoning_effort"], str):
        mapped = _AUX_TOP_EFFORT_MAP.get(d["reasoning_effort"].strip().lower())
        if mapped is not None and mapped != d["reasoning_effort"]:
            d["reasoning_effort"] = mapped
            changed = True
        if d["reasoning_effort"] == "none" and ctk.get("enable_thinking") is not False:
            ctk["enable_thinking"] = False
            changed = True

    r_obj = d.get("reasoning")
    if isinstance(r_obj, dict) and isinstance(r_obj.get("effort"), str):
        mapped = _AUX_TOP_EFFORT_MAP.get(r_obj["effort"].strip().lower())
        if mapped is not None:
            if mapped != r_obj["effort"]:
                d["reasoning"] = {**r_obj, "effort": mapped}
                changed = True
            if mapped == "none" and ctk.get("enable_thinking") is not False:
                ctk["enable_thinking"] = False
                changed = True

    if ctk.get("reasoning_effort") == "off" and ctk.get("enable_thinking") is True:
        ctk["enable_thinking"] = False
        changed = True
    elif ctk.get("enable_thinking") is False:
        if "reasoning_effort" in d and d.get("reasoning_effort") not in (None, "none"):
            d["reasoning_effort"] = "none"
            changed = True
        if ctk.get("reasoning_effort") not in (None, "off"):
            ctk["reasoning_effort"] = "off"
            changed = True

    if ctk:
        if not isinstance(orig_ctk, dict) or orig_ctk != ctk:
            d["chat_template_kwargs"] = ctk
            changed = True
    elif had_ctk:
        d.pop("chat_template_kwargs", None)
        changed = True

    return changed


def decide_route(
    method: str,
    path: str,
    headers: Any,
    raw: bytes,
    aux_healthy: bool,
    auto_divert_compact: bool,
    auto_mode_enabled: bool,
) -> RouteDecision:
    routable = method.upper() == "POST" and any(
        path.rstrip("/").endswith(suf) for suf in ROUTABLE_PATH_SUFFIXES
    )
    def _hdr(name: str) -> str:
        v = headers.get(name)
        if v is None and hasattr(headers, "items"):
            nl = name.lower()
            for hk, hv in headers.items():
                if str(hk).lower() == nl:
                    v = hv
                    break
        return str(v or "").strip().lower()

    hdr_target = _hdr("x-route-target")
    hdr_mode = _hdr("x-route-mode")

    if not routable or not raw:
        if hdr_target == "aux":
            return RouteDecision("aux", "header_aux", AUX_MODEL, raw, None, False)
        return RouteDecision("primary", "passthrough", PRIMARY_MODEL, raw, None, False)

    try:
        d = json.loads(raw)
    except Exception:  # noqa: BLE001
        if hdr_target == "aux":
            return RouteDecision("aux", "header_aux", AUX_MODEL, raw, None, False)
        return RouteDecision("primary", "passthrough", PRIMARY_MODEL, raw, None, False)

    if not isinstance(d, dict):
        return RouteDecision("primary", "passthrough", PRIMARY_MODEL, raw, None, False)

    orig_model = d.get("model") if isinstance(d.get("model"), str) else None
    norm_model = orig_model.strip().lower() if orig_model else ""

    target = "primary"
    reason = "explicit_primary"
    info: PromptInfo | None = None

    if hdr_target == "primary":
        target, reason = "primary", "header_primary"
    elif hdr_target == "aux":
        target, reason = "aux", "header_aux"
    elif norm_model in AUX_ALIASES:
        target, reason = "aux", "explicit_aux"
    elif (norm_model == "auto" or hdr_mode == "auto") and auto_mode_enabled:
        info = _inspect_payload(d, len(raw))
        go_aux, auto_reason = is_light_auto_task(path, d, info)
        if go_aux and aux_healthy:
            target, reason = "aux", auto_reason
        elif go_aux and not aux_healthy:
            target, reason = "primary", "aux_unhealthy_fallback"
        else:
            target, reason = "primary", "auto_primary"
    else:
        if (
            auto_divert_compact
            and aux_healthy
            and (norm_model == "" or norm_model in PRIMARY_ALIASES or norm_model == "auto")
        ):
            info = _inspect_payload(d, len(raw))
            if is_compaction_prompt(d, info):
                target, reason = "aux", "auto_compact"
            else:
                target, reason = "primary", "explicit_primary"

    served_model = AUX_MODEL if target == "aux" else PRIMARY_MODEL
    modified = False

    if INJECT_USAGE and path.rstrip("/").endswith("/chat/completions"):
        if d.get("stream") and "stream_options" not in d:
            d["stream_options"] = {"include_usage": True}
            modified = True

    if target == "aux":
        if orig_model != AUX_MODEL:
            d["model"] = AUX_MODEL
            modified = True
        if _normalize_aux_thinking_payload(d):
            modified = True
        if (
            AUX_FAST_DISABLE_THINKING
            and path.rstrip("/").endswith("/chat/completions")
            and (
                reason in ("auto_compact", "auto_extract", "auto_light", "auto_short")
                or norm_model in AUX_FAST_ALIASES
            )
            and "enable_thinking" not in (d.get("chat_template_kwargs") or {})
            and "reasoning_effort" not in d
            and "reasoning" not in d
        ):
            ctk = dict(d.get("chat_template_kwargs") or {})
            ctk["enable_thinking"] = False
            d["chat_template_kwargs"] = ctk
            modified = True
    else:
        if orig_model is not None and orig_model != PRIMARY_MODEL:
            d["model"] = PRIMARY_MODEL
            modified = True

    fwd_bytes = json.dumps(d, ensure_ascii=False).encode("utf-8") if modified else raw
    return RouteDecision(
        target=target,
        reason=reason,
        served_model=served_model,
        forward_body=fwd_bytes,
        orig_model=orig_model,
        body_modified=modified,
    )


async def is_aux_healthy(force: bool = False) -> bool:
    global _aux_health_ts, _aux_health_ok
    if _aux_client is None:
        return False
    now = time.monotonic()
    if not force and (now - _aux_health_ts) < 5.0:
        return _aux_health_ok
    ok = False
    try:
        r = await _aux_client.get("/health", timeout=1.5)
        ok = r.status_code == 200
    except Exception:  # noqa: BLE001
        ok = False
    _aux_health_ts = now
    _aux_health_ok = ok
    return ok


async def probe_health(client: httpx.AsyncClient | None) -> bool:
    if client is None:
        return False
    try:
        r = await client.get("/health", timeout=2.0)
        return r.status_code == 200
    except Exception:  # noqa: BLE001
        return False


# ── 生命周期 ─────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _primary_client, _aux_client
    if not UPSTREAM_KEY:
        raise RuntimeError("VLLM_API_KEY 未设置")
    if not MASTER_KEY:
        raise RuntimeError("GATEWAY_MASTER_KEY 未设置")
    init_db()
    _primary_client = httpx.AsyncClient(
        base_url=UPSTREAM, timeout=httpx.Timeout(None, connect=10.0), follow_redirects=False
    )
    _aux_client = httpx.AsyncClient(
        base_url=AUX_UPSTREAM, timeout=httpx.Timeout(None, connect=5.0), follow_redirects=False
    )
    await is_aux_healthy(force=True)
    try:
        yield
    finally:
        if _primary_client:
            await _primary_client.aclose()
        if _aux_client:
            await _aux_client.aclose()


app = FastAPI(
    title="vllm-gateway",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)


@app.middleware("http")
async def reject_unsafe_paths(request: Request, call_next):
    raw_bytes = request.scope.get("raw_path")
    raw_str = (
        raw_bytes.decode("latin-1") if isinstance(raw_bytes, (bytes, bytearray)) else ""
    )
    decoded_str = request.url.path or ""
    reason = _is_unsafe_path(raw_str, decoded_str)
    if reason is not None:
        _log_sec("unsafe_path_rejected", request, detail=reason)
        return err(400, "非法请求路径", code="invalid_request_error")
    return await call_next(request)


# ── 内置管理页（同源，零依赖） ───────────────────────────────────────────
_UI_HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>vLLM 网关 · 密钥与双上游路由管理</title>
<style>
 :root{--bg:#0f1115;--card:#171a21;--line:#262b36;--fg:#e6e9ef;--dim:#9aa4b2;--acc:#4c8dff;--danger:#ff5d5d;--ok:#3ddc84}
 *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 -apple-system,Segoe UI,Roboto,"Helvetica Neue",Arial,"PingFang SC","Microsoft YaHei",sans-serif}
 header{padding:18px 24px;border-bottom:1px solid var(--line);display:flex;gap:12px;align-items:center;flex-wrap:wrap}
 h1{font-size:16px;margin:0;font-weight:600} .dim{color:var(--dim)}
 main{padding:20px 24px;max-width:1180px;margin:0 auto}
 .card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin-bottom:16px}
 label{display:block;font-size:12px;color:var(--dim);margin-bottom:6px}
 input{background:#0d1016;border:1px solid var(--line);color:var(--fg);border-radius:8px;padding:9px 11px;font:inherit;width:100%}
 .row{display:flex;gap:10px;flex-wrap:wrap;align-items:end} .row>div{flex:1;min-width:220px}
 button{background:var(--acc);color:#fff;border:0;border-radius:8px;padding:9px 16px;font:inherit;cursor:pointer}
 button.ghost{background:transparent;border:1px solid var(--line);color:var(--fg)}
 button.danger{background:transparent;border:1px solid var(--danger);color:var(--danger);padding:5px 10px;font-size:12px}
 button:disabled{opacity:.45;cursor:not-allowed}
 table{width:100%;border-collapse:collapse;font-size:13px} th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
 th{color:var(--dim);font-weight:500;font-size:12px} tr:hover td{background:#1c2028}
 code{background:#0d1016;border:1px solid var(--line);border-radius:6px;padding:2px 6px;font-size:12px}
 .badge{font-size:11px;padding:2px 8px;border-radius:999px;border:1px solid var(--line);color:var(--dim)}
 .badge.on{color:var(--ok);border-color:#1f4d36} .badge.off{color:var(--danger);border-color:#4d1f1f}
 .msg{margin-top:10px;font-size:13px} .msg.err{color:var(--danger)} .msg.ok{color:var(--ok)}
 .keybox{display:flex;gap:8px;align-items:center;margin-top:10px} .keybox code{flex:1;overflow:auto;padding:8px 10px}
 .hint{font-size:12px;color:var(--dim);margin-top:6px}
</style></head><body>
<header>
  <h1>vLLM 网关 · 密钥与双上游路由管理</h1>
  <span class="badge" id="conn">未验证</span>
  <span class="dim" id="gwinfo"></span>
  <span style="flex:1"></span>
  <button class="ghost" id="logout">清除 master key</button>
</header>
<main>
  <div class="card">
    <label>管理面密钥（Master Key，只存本标签页 sessionStorage）</label>
    <div class="row">
      <div><input id="mk" type="password" placeholder="粘贴 master.key 内容" autocomplete="off"></div>
      <div style="flex:0"><button id="save">保存并连接</button></div>
    </div>
    <div class="msg" id="msg1"></div>
  </div>

  <div class="card" id="routeCard" style="display:none">
    <div class="row" style="margin-bottom:10px">
      <div><strong>双上游路由状态与开关</strong></div>
      <div style="flex:0"><button class="ghost" id="refreshRoute">刷新路由</button></div>
    </div>
    <div id="routeInfo" class="hint" style="margin-bottom:10px"></div>
    <div class="row">
      <div style="flex:0"><button class="ghost" id="toggleCompact">切换自动分流会话压缩</button></div>
      <div style="flex:0"><button class="ghost" id="toggleAuto">切换 model=auto 启发式</button></div>
    </div>
    <div class="msg" id="msgRoute"></div>
  </div>

  <div class="card">
    <label>新建密钥</label>
    <div class="row">
      <div><input id="alias" placeholder="别名，例如 team-a"></div>
      <div style="flex:0"><button id="create">生成</button></div>
    </div>
    <div id="newkey"></div>
    <div class="hint">密钥只显示这一次；服务端只保存 sha256，无法反查。</div>
  </div>

  <div class="card">
    <div class="row" style="margin-bottom:10px">
      <div><strong>密钥与用量</strong></div>
      <div style="flex:0"><button class="ghost" id="refresh">刷新</button></div>
    </div>
    <table><thead><tr>
      <th>ID</th><th>别名</th><th>状态</th><th>请求数</th><th>prompt</th><th>completion</th><th>cached</th><th>usage缺失</th><th>操作</th>
    </tr></thead><tbody id="rows"><tr><td colspan="9" class="dim">（先保存 master key）</td></tr></tbody></table>
    <div class="msg" id="msg2"></div>
  </div>

  <div class="card" id="detailCard" style="display:none">
    <div class="row" style="margin-bottom:10px">
      <div><strong>明细 · key <span id="detailId"></span></strong></div>
      <div style="flex:0"><button class="ghost" id="closeDetail">关闭</button></div>
    </div>
    <table><thead><tr><th>时间</th><th>路径</th><th>路由</th><th>原因</th><th>模型</th><th>prompt</th><th>completion</th><th>cached</th><th>状态</th><th>耗时</th></tr></thead>
    <tbody id="detailRows"></tbody></table>
  </div>
</main>
<script>
const $ = id => document.getElementById(id);
const store = sessionStorage;
let MK = store.getItem("gw_master") || "";
let ROUTE_STATE = null;

function msg(el, text, cls){ const e=$(el); e.textContent = text || ""; e.className = "msg " + (cls||""); }
function headers(){ return {"Authorization":"Bearer " + MK, "Content-Type":"application/json"}; }

async function api(path, opt){
  const r = await fetch(path, Object.assign({headers: headers()}, opt||{}));
  let body = null;
  try { body = await r.json(); } catch(e){}
  if(!r.ok) throw new Error((body && body.error && body.error.message) || (body && body.detail) || ("HTTP " + r.status));
  return body;
}

async function refreshRouting(){
  try{
    const r = await api("/admin/routing");
    ROUTE_STATE = r;
    $("routeCard").style.display = "block";
    const p = r.primary, a = r.aux;
    const statsStr = (r.by_target||[]).map(x => `${x.route_target}: ${x.requests} reqs / ${x.completion_tokens} gen`).join(" | ");
    $("routeInfo").innerHTML =
      `Primary: <code>${esc(p.model)}</code> (${esc(p.url)}) <span class="badge ${p.healthy?'on':'off'}">${p.healthy?'在线':'离线'}</span> &nbsp;|&nbsp; ` +
      `Aux(GPU0): <code>${esc(a.model)}</code> (${esc(a.url)}) <span class="badge ${a.healthy?'on':'off'}">${a.healthy?'在线':'离线'}</span><br>` +
      `auto_divert_compact: <span class="badge ${r.auto_divert_compact?'on':'off'}">${r.auto_divert_compact?'开启':'关闭'}</span> &nbsp;|&nbsp; ` +
      `auto_mode_enabled: <span class="badge ${r.auto_mode_enabled?'on':'off'}">${r.auto_mode_enabled?'开启':'关闭'}</span>` +
      (statsStr ? `<br>累计路由统计: ${esc(statsStr)}` : "");
    msg("msgRoute", "", "");
  }catch(e){ msg("msgRoute", e.message, "err"); }
}

async function connect(){
  if(!MK){ msg("msg1","请先填入 master key","err"); return; }
  store.setItem("gw_master", MK);
  try {
    const s = await api("/admin/stats");
    $("conn").textContent = "已连接"; $("conn").className = "badge on";
    msg("msg1","验证通过，共 " + s.stats.length + " 把密钥","ok");
    await Promise.all([refresh(), refreshRouting()]);
  } catch(e){
    $("conn").textContent = "验证失败"; $("conn").className = "badge off";
    msg("msg1", e.message, "err");
  }
}

async function refresh(){
  try{
    const [ks, st] = await Promise.all([api("/admin/keys"), api("/admin/stats")]);
    const m = new Map(st.stats.map(x => [x.id, x]));
    const tb = $("rows"); tb.innerHTML = "";
    if(!ks.keys.length){ tb.innerHTML = '<tr><td colspan="9" class="dim">还没有密钥</td></tr>'; return; }
    for(const k of ks.keys){
      const s = m.get(k.id) || {requests:0,prompt_tokens:0,completion_tokens:0,cached_tokens:0,usage_missing:0};
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${k.id}</td><td>${esc(k.alias||"—")}</td>
        <td><span class="badge ${k.revoked?"off":"on"}">${k.revoked?"已吊销":"有效"}</span></td>
        <td>${s.requests}</td><td>${s.prompt_tokens}</td><td>${s.completion_tokens}</td>
        <td>${s.cached_tokens}</td><td>${s.usage_missing}</td>
        <td><button class="ghost" data-act="detail" data-id="${k.id}" style="padding:5px 10px;font-size:12px">明细</button>
            ${k.revoked?"":`<button class="danger" data-act="revoke" data-id="${k.id}">吊销</button>`}</td>`;
      tb.appendChild(tr);
    }
    msg("msg2","","");
  }catch(e){ msg("msg2", e.message, "err"); }
}

function esc(s){ return String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c])); }

async function create(){
  const alias = $("alias").value.trim();
  try{
    const d = await api("/admin/keys", {method:"POST", body: JSON.stringify({alias})});
    $("newkey").innerHTML = `<div class="keybox"><code id="nk">${esc(d.key)}</code>
      <button class="ghost" id="copy">复制</button></div>
      <div class="hint">别名 ${esc(alias||"—")} · id=${d.id} · 只显示这一次</div>`;
    $("copy").onclick = () => { navigator.clipboard.writeText(d.key); msg("msg2","已复制","ok"); };
    $("alias").value = "";
    await refresh();
  }catch(e){ msg("msg2", e.message, "err"); }
}

async function revoke(id){
  if(!confirm("确认吊销 key id=" + id + "？吊销后立即 401。")) return;
  try{ await api("/admin/keys/" + id, {method:"DELETE"}); msg("msg2","已吊销 id=" + id,"ok"); await refresh(); }
  catch(e){ msg("msg2", e.message, "err"); }
}

async function detail(id){
  try{
    const d = await api("/admin/usage?key_id=" + id + "&limit=100");
    $("detailCard").style.display = "block"; $("detailId").textContent = id;
    const tb = $("detailRows"); tb.innerHTML = "";
    if(!d.usage.length){ tb.innerHTML = '<tr><td colspan="10" class="dim">暂无记录</td></tr>'; return; }
    for(const u of d.usage){
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${new Date(u.ts*1000).toLocaleString()}</td><td>${esc(u.path)}</td>
        <td>${esc(u.route_target||"primary")}</td><td>${esc(u.route_reason||"")}</td><td>${esc(u.model||"")}</td>
        <td>${u.prompt_tokens}</td><td>${u.completion_tokens}</td><td>${u.cached_tokens}</td>
        <td>${u.status}</td><td>${u.latency_ms} ms</td>`;
      tb.appendChild(tr);
    }
  }catch(e){ msg("msg2", e.message, "err"); }
}

$("toggleCompact").onclick = async () => {
  if(!ROUTE_STATE) return;
  await api("/admin/routing", {method:"POST", body: JSON.stringify({auto_divert_compact: !ROUTE_STATE.auto_divert_compact})});
  await refreshRouting();
};
$("toggleAuto").onclick = async () => {
  if(!ROUTE_STATE) return;
  await api("/admin/routing", {method:"POST", body: JSON.stringify({auto_mode_enabled: !ROUTE_STATE.auto_mode_enabled})});
  await refreshRouting();
};
$("refreshRoute").onclick = refreshRouting;
$("save").onclick = () => { MK = $("mk").value.trim(); connect(); };
$("mk").addEventListener("keydown", e => { if(e.key === "Enter"){ MK = $("mk").value.trim(); connect(); } });
$("create").onclick = create;
$("alias").addEventListener("keydown", e => { if(e.key === "Enter") create(); });
$("refresh").onclick = refresh;
$("closeDetail").onclick = () => { $("detailCard").style.display = "none"; };
$("logout").onclick = () => { store.removeItem("gw_master"); MK=""; $("mk").value=""; $("conn").textContent="未验证"; $("conn").className="badge"; $("routeCard").style.display="none"; $("rows").innerHTML='<tr><td colspan="9" class="dim">（先保存 master key）</td></tr>'; };
$("rows").addEventListener("click", e => {
  const b = e.target.closest("button[data-act]"); if(!b) return;
  const id = Number(b.dataset.id);
  if(b.dataset.act === "revoke") revoke(id); else detail(id);
});

(async () => {
  try{
    const r = await fetch("/admin/stats");
    if(r.status === 401) $("gwinfo").textContent = "网关在线（需要 master key）";
  }catch(e){}
  if(MK){ $("mk").value = MK; connect(); }
})();
</script></body></html>
"""


@app.get("/admin/ui", response_class=HTMLResponse)
async def admin_ui() -> HTMLResponse:
    if not ENABLE_ADMIN_UI:
        raise HTTPException(status_code=404, detail="not found")
    return HTMLResponse(_UI_HTML)


# ── 管理面 ───────────────────────────────────────────────────────────────
def need_master(request: Request) -> None:
    tok = bearer(request)
    if not MASTER_KEY or not tok or not secrets.compare_digest(tok, MASTER_KEY):
        _log_sec("admin_auth_failed", request)
        raise HTTPException(status_code=401, detail="master key required")


@app.post("/admin/keys")
async def create_key(request: Request) -> dict[str, Any]:
    need_master(request)
    body = {}
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        body = {}
    alias = str(body.get("alias") or "")
    token = "sk-" + secrets.token_hex(24)
    with closing(db()) as c:
        cur = c.execute(
            "INSERT INTO keys(key_hash,alias,created_at) VALUES(?,?,?)",
            (h(token), alias, time.time()),
        )
        c.commit()
        kid = cur.lastrowid
    return {
        "id": kid,
        "alias": alias,
        "key": token,
        "note": "密钥只显示这一次；服务端只存 sha256",
    }


@app.get("/admin/keys")
async def list_keys(request: Request) -> dict[str, Any]:
    need_master(request)
    with closing(db()) as c:
        rows = c.execute(
            "SELECT id,alias,created_at,revoked FROM keys ORDER BY id"
        ).fetchall()
    return {
        "keys": [
            {"id": r[0], "alias": r[1], "created_at": r[2], "revoked": bool(r[3])}
            for r in rows
        ]
    }


@app.delete("/admin/keys/{kid}")
async def revoke_key(kid: int, request: Request) -> dict[str, Any]:
    need_master(request)
    with closing(db()) as c:
        c.execute("UPDATE keys SET revoked=1 WHERE id=?", (kid,))
        c.commit()
    return {"id": kid, "revoked": True}


@app.get("/admin/stats")
async def stats(request: Request) -> dict[str, Any]:
    need_master(request)
    with closing(db()) as c:
        rows = c.execute(
            """
            SELECT k.id, k.alias, k.revoked,
                   COUNT(u.id), COALESCE(SUM(u.prompt_tokens),0),
                   COALESCE(SUM(u.completion_tokens),0), COALESCE(SUM(u.cached_tokens),0),
                   COALESCE(SUM(u.usage_missing),0), MAX(u.ts)
            FROM keys k LEFT JOIN usage u ON u.key_id=k.id GROUP BY k.id ORDER BY k.id
            """
        ).fetchall()
    return {
        "stats": [
            {
                "id": r[0],
                "alias": r[1],
                "revoked": bool(r[2]),
                "requests": r[3],
                "prompt_tokens": r[4],
                "completion_tokens": r[5],
                "cached_tokens": r[6],
                "usage_missing": r[7],
                "last_ts": r[8],
            }
            for r in rows
        ]
    }


@app.get("/admin/usage")
async def usage(
    key_id: int, limit: int = 50, request: Request = None  # type: ignore[assignment]
) -> dict[str, Any]:
    need_master(request)  # type: ignore[arg-type]
    limit = max(1, min(limit, 1000))
    with closing(db()) as c:
        rows = c.execute(
            "SELECT ts,path,model,prompt_tokens,completion_tokens,cached_tokens,"
            "status,latency_ms,COALESCE(route_target,'primary'),COALESCE(route_reason,'')"
            " FROM usage WHERE key_id=? ORDER BY id DESC LIMIT ?",
            (key_id, limit),
        ).fetchall()
    return {
        "usage": [
            {
                "ts": r[0],
                "path": r[1],
                "model": r[2],
                "prompt_tokens": r[3],
                "completion_tokens": r[4],
                "cached_tokens": r[5],
                "status": r[6],
                "latency_ms": r[7],
                "route_target": r[8],
                "route_reason": r[9],
            }
            for r in rows
        ]
    }


@app.get("/admin/routing")
async def get_routing(request: Request) -> dict[str, Any]:
    need_master(request)
    p_ok, a_ok = await asyncio.gather(
        probe_health(_primary_client), is_aux_healthy(force=True)
    )
    with closing(db()) as c:
        by_target = c.execute(
            """
            SELECT COALESCE(route_target, 'primary') AS rt,
                   COUNT(*),
                   COALESCE(SUM(prompt_tokens), 0),
                   COALESCE(SUM(completion_tokens), 0),
                   COALESCE(SUM(cached_tokens), 0)
            FROM usage GROUP BY rt ORDER BY COUNT(*) DESC
            """
        ).fetchall()
    return {
        "primary": {
            "url": UPSTREAM,
            "model": PRIMARY_MODEL,
            "aliases": sorted(PRIMARY_ALIASES),
            "healthy": p_ok,
        },
        "aux": {
            "url": AUX_UPSTREAM,
            "model": AUX_MODEL,
            "aliases": sorted(AUX_ALIASES),
            "healthy": a_ok,
            "max_context_tokens": AUX_MAX_CONTEXT_TOKENS,
            "fast_disable_thinking": AUX_FAST_DISABLE_THINKING,
        },
        "auto_divert_compact": _auto_divert_compact,
        "auto_mode_enabled": _auto_mode_enabled,
        "by_target": [
            {
                "route_target": r[0],
                "requests": r[1],
                "prompt_tokens": r[2],
                "completion_tokens": r[3],
                "cached_tokens": r[4],
            }
            for r in by_target
        ],
    }


@app.post("/admin/routing")
async def update_routing(request: Request) -> dict[str, Any]:
    need_master(request)
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="invalid JSON body")
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="body must be object")
    divert = body.get("auto_divert_compact")
    auto_en = body.get("auto_mode_enabled")
    if divert is not None and not isinstance(divert, bool):
        raise HTTPException(status_code=400, detail="auto_divert_compact must be boolean")
    if auto_en is not None and not isinstance(auto_en, bool):
        raise HTTPException(status_code=400, detail="auto_mode_enabled must be boolean")
    set_runtime_config(auto_divert_compact=divert, auto_mode_enabled=auto_en)
    return await get_routing(request)


# ── 健康检查与 /v1/models 聚合 ────────────────────────────────────────────
@app.get("/health")
async def health(request: Request) -> JSONResponse:
    p_ok, a_ok = await asyncio.gather(
        probe_health(_primary_client), is_aux_healthy(force=True)
    )
    tok = bearer(request)
    is_admin = bool(MASTER_KEY and tok and secrets.compare_digest(tok, MASTER_KEY))
    status_code = 200 if p_ok else 503
    if not is_admin:
        return JSONResponse(
            {"status": "ok" if p_ok else "degraded"}, status_code=status_code
        )
    payload = {
        "status": "ok" if p_ok else "degraded",
        "primary": {"ok": p_ok, "model": PRIMARY_MODEL, "url": UPSTREAM},
        "aux": {"ok": a_ok, "model": AUX_MODEL, "url": AUX_UPSTREAM},
    }
    return JSONResponse(payload, status_code=status_code)


async def _fetch_merged_models() -> list[dict[str, Any]]:
    async def _fetch(client: httpx.AsyncClient | None, key: str) -> list[dict[str, Any]]:
        if client is None:
            return []
        try:
            hd = {"Accept-Encoding": "identity"}
            if key:
                hd["Authorization"] = f"Bearer {key}"
            r = await client.get("/v1/models", headers=hd, timeout=3.0)
            if r.status_code == 200:
                data = r.json().get("data")
                return data if isinstance(data, list) else []
        except Exception:  # noqa: BLE001
            pass
        return []

    p_list, a_list = await asyncio.gather(
        _fetch(_primary_client, UPSTREAM_KEY), _fetch(_aux_client, AUX_KEY)
    )
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in p_list + a_list:
        mid = item.get("id") if isinstance(item, dict) else None
        if isinstance(mid, str) and mid not in seen:
            seen.add(mid)
            merged.append(item)
    if "auto" not in seen:
        merged.append(
            {
                "id": "auto",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "gateway-router",
                "routing_targets": [PRIMARY_MODEL, AUX_MODEL],
            }
        )
    return merged


@app.get("/v1/models")
async def models(request: Request) -> Response:
    tok = bearer(request)
    if not tok:
        _log_sec("models_auth_missing", request)
        return err(401, "缺少 Authorization: Bearer <key>")
    if key_id_for(tok) is None:
        _log_sec("models_auth_invalid", request)
        return err(401, "无效或已吊销的 key")
    return JSONResponse({"object": "list", "data": await _fetch_merged_models()}, status_code=200)


@app.get("/v1/models/{model_id:str}")
async def model_detail(model_id: str, request: Request) -> Response:
    tok = bearer(request)
    if not tok:
        _log_sec("models_auth_missing", request)
        return err(401, "缺少 Authorization: Bearer <key>")
    if key_id_for(tok) is None:
        _log_sec("models_auth_invalid", request)
        return err(401, "无效或已吊销的 key")
    for item in await _fetch_merged_models():
        if item.get("id") == model_id:
            return JSONResponse(item, status_code=200)
    return err(404, f"模型不存在: {model_id}", code="model_not_found")


# ── 代理转发 ─────────────────────────────────────────────────────────────
@app.api_route(
    "/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
)
async def proxy(path: str, request: Request) -> Response:
    full = "/" + path

    # 所有代理路径必须先通过虚拟 key 鉴权，绝不向未鉴权请求注入上游密钥
    tok = bearer(request)
    if not tok:
        _log_sec("proxy_auth_missing", request)
        return err(401, "缺少 Authorization: Bearer <key>")
    key_id = key_id_for(tok)
    if key_id is None:
        _log_sec("proxy_auth_invalid", request)
        return err(401, "无效或已吊销的 key")

    allowed_methods = ALLOWED_PROXY_ENDPOINTS.get(full)
    if allowed_methods is None:
        _log_sec("proxy_endpoint_blocked", request)
        return err(404, "未开放的接口路径", code="not_found")
    if request.method.upper() not in allowed_methods:
        _log_sec("proxy_method_blocked", request)
        return err(
            405, f"不支持的 HTTP 方法: {request.method}", code="method_not_allowed"
        )

    raw = await body_bytes(request)
    aux_ok = await is_aux_healthy()
    dec = decide_route(
        request.method,
        full,
        request.headers,
        raw,
        aux_healthy=aux_ok,
        auto_divert_compact=_auto_divert_compact,
        auto_mode_enabled=_auto_mode_enabled,
    )

    client = _aux_client if dec.target == "aux" else _primary_client
    api_key = AUX_KEY if dec.target == "aux" else UPSTREAM_KEY
    fwd_body = dec.forward_body
    url = full + (("?" + request.url.query) if request.url.query else "")
    hdrs = upstream_headers(request, api_key)

    t0 = time.time()
    try:
        req = client.build_request(request.method, url, content=fwd_body, headers=hdrs)  # type: ignore[union-attr]
        _assert_safe_upstream_request(client, req, full)  # type: ignore[arg-type]
        up = await client.send(req, stream=True)  # type: ignore[union-attr]
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        if dec.target == "aux" and dec.reason.startswith("auto_"):
            global _aux_health_ts, _aux_health_ok
            _aux_health_ts = time.monotonic()
            _aux_health_ok = False
            fb_body = raw
            try:
                d_fb = json.loads(raw)
                if isinstance(d_fb, dict):
                    om = d_fb.get("model")
                    if isinstance(om, str) and om != PRIMARY_MODEL:
                        d_fb["model"] = PRIMARY_MODEL
                        fb_body = json.dumps(d_fb, ensure_ascii=False).encode("utf-8")
            except Exception:  # noqa: BLE001
                pass
            dec = RouteDecision(
                target="primary",
                reason=f"{dec.reason}_fallback",
                served_model=PRIMARY_MODEL,
                forward_body=fb_body,
                orig_model=dec.orig_model,
                body_modified=(fb_body != raw),
            )
            client = _primary_client
            hdrs = upstream_headers(request, UPSTREAM_KEY)
            try:
                req = client.build_request(request.method, url, content=fb_body, headers=hdrs)  # type: ignore[union-attr]
                _assert_safe_upstream_request(client, req, full)  # type: ignore[arg-type]
                up = await client.send(req, stream=True)  # type: ignore[union-attr]
            except HTTPException:
                raise
            except Exception as exc2:  # noqa: BLE001
                return err(502, f"主/备上游均不可达：{type(exc2).__name__}: {exc2}", "bad_gateway")
        else:
            return err(502, f"上游不可达（{dec.target}）：{type(exc).__name__}: {exc}", "bad_gateway")

    out_headers = {
        k: v
        for k, v in up.headers.items()
        if k.lower() not in HOP and k.lower() not in GATEWAY_RESP_HEADERS
    }
    out_headers["X-Gateway-Upstream"] = dec.target
    out_headers["X-Gateway-Model"] = dec.served_model
    out_headers["X-Gateway-Route-Reason"] = dec.reason
    ctype = up.headers.get("content-type", "")

    if "text/event-stream" not in ctype:
        try:
            payload = await up.aread()
        finally:
            await up.aclose()
        ms = int((time.time() - t0) * 1000)
        if key_id is not None:
            u = parse_usage(payload)
            model = dec.served_model
            try:
                m = json.loads(payload).get("model")
                if isinstance(m, str) and m:
                    model = m
            except Exception:  # noqa: BLE001
                pass
            record(
                key_id,
                full,
                model,
                u,
                up.status_code,
                ms,
                route_target=dec.target,
                route_reason=dec.reason,
            )
        return Response(content=payload, status_code=up.status_code, headers=out_headers)

    tail = bytearray()

    async def gen():
        try:
            async for chunk in up.aiter_raw():
                if chunk:
                    tail.extend(chunk)
                    if len(tail) > 65536:
                        del tail[: len(tail) - 65536]
                    yield chunk
        finally:
            await up.aclose()
            if key_id is not None:
                tb = bytes(tail)
                model = parse_model_from_sse(tb) or dec.served_model
                record(
                    key_id,
                    full,
                    model,
                    parse_usage(tb),
                    up.status_code,
                    int((time.time() - t0) * 1000),
                    route_target=dec.target,
                    route_reason=dec.reason,
                )

    return StreamingResponse(gen(), status_code=up.status_code, headers=out_headers)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("GATEWAY_HOST", "127.0.0.1"),
        port=int(os.environ.get("GATEWAY_PORT", "4000")),
        log_level=os.environ.get("GATEWAY_LOG_LEVEL", "warning"),
        access_log=False,
    )
