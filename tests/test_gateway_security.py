"""Offline ASGI security & regression tests for common/deploy/gateway/gateway.py."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sqlite3
import sys
import urllib.parse
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import pytest


GATEWAY_PATH = Path(__file__).resolve().parents[1] / "common" / "deploy" / "gateway" / "gateway.py"


async def asgi_request(
    app: Any,
    method: str,
    raw_target: str,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    """Invoke FastAPI app directly via ASGI preserving unnormalized raw_path."""
    if "?" in raw_target:
        raw_path_s, raw_qs_s = raw_target.split("?", 1)
    else:
        raw_path_s, raw_qs_s = raw_target, ""
    raw_path = raw_path_s.encode("latin-1")
    decoded_path = urllib.parse.unquote(raw_path_s)
    query_string = raw_qs_s.encode("latin-1")

    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]
    if body and not any(k == b"content-length" for k, _ in raw_headers):
        raw_headers.append((b"content-length", str(len(body)).encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": decoded_path,
        "raw_path": raw_path,
        "query_string": query_string,
        "headers": raw_headers,
        "client": ("127.0.0.1", 54321),
        "server": ("127.0.0.1", 4000),
    }

    sent = False

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    status_code = 0
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
            for k, v in message.get("headers", []):
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    return status_code, resp_headers, b"".join(chunks)


@pytest.fixture()
def gw_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "gateway.db"
    monkeypatch.setenv("GATEWAY_DB", str(db_file))
    monkeypatch.setenv("VLLM_API_KEY", "upstream-primary-dummy")
    monkeypatch.setenv("AUX_API_KEY", "upstream-aux-dummy")
    monkeypatch.setenv("GATEWAY_MASTER_KEY", "master-dummy-secret")
    monkeypatch.setenv("UPSTREAM_BASE", "http://127.0.0.1:8700")
    monkeypatch.setenv("AUX_UPSTREAM_BASE", "http://127.0.0.1:8701")
    monkeypatch.setenv("PRIMARY_MODEL", "DeepSeek-V4.1-Flash")
    monkeypatch.setenv("AUX_MODEL", "Qwen4-35B-A3B")
    monkeypatch.delenv("GATEWAY_ENABLE_ADMIN_UI", raising=False)

    mod_name = "gateway_sec_test_mod"
    spec = importlib.util.spec_from_file_location(mod_name, GATEWAY_PATH)
    assert spec and spec.loader
    gw = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = gw
    spec.loader.exec_module(gw)
    gw.init_db()

    recorded: list[dict[str, Any]] = []

    def _make_handler(tag: str):
        def _handler(request: httpx.Request) -> httpx.Response:
            recorded.append(
                {
                    "upstream": tag,
                    "method": request.method,
                    "url": str(request.url),
                    "path": request.url.path,
                    "auth": request.headers.get("authorization", ""),
                    "body": request.content,
                }
            )
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            if request.url.path == "/v1/models":
                mid = "DeepSeek-V4.1-Flash" if tag == "primary" else "Qwen4-35B-A3B"
                return httpx.Response(
                    200,
                    json={"object": "list", "data": [{"id": mid, "object": "model"}]},
                )
            model_name = "DeepSeek-V4.1-Flash" if tag == "primary" else "Qwen4-35B-A3B"
            return httpx.Response(
                200,
                json={
                    "id": f"resp-{tag}",
                    "model": model_name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                },
            )

        return _handler

    primary_client = httpx.AsyncClient(
        base_url="http://127.0.0.1:8700",
        transport=httpx.MockTransport(_make_handler("primary")),
        follow_redirects=False,
    )
    aux_client = httpx.AsyncClient(
        base_url="http://127.0.0.1:8701",
        transport=httpx.MockTransport(_make_handler("aux")),
        follow_redirects=False,
    )
    gw._primary_client = primary_client
    gw._aux_client = aux_client
    gw._aux_health_ok = True
    gw._aux_health_ts = 1e18

    # Seed one valid key and one revoked key directly in temp DB
    valid_key = "sk-test-valid-key-0001"
    revoked_key = "sk-test-revoked-key-0002"
    with closing(gw.db()) as c:
        c.execute(
            "INSERT INTO keys(key_hash,alias,created_at,revoked) VALUES(?,?,?,0)",
            (gw.h(valid_key), "valid", 1.0),
        )
        c.execute(
            "INSERT INTO keys(key_hash,alias,created_at,revoked) VALUES(?,?,?,1)",
            (gw.h(revoked_key), "revoked", 1.0),
        )
        c.commit()

    def call(
        method: str,
        raw_target: str,
        headers: dict[str, str] | None = None,
        json_body: Any = None,
    ) -> tuple[int, dict[str, str], bytes]:
        hdrs = dict(headers or {})
        raw = b""
        if json_body is not None:
            raw = json.dumps(json_body).encode("utf-8")
            hdrs.setdefault("content-type", "application/json")
        return asyncio.run(asgi_request(gw.app, method, raw_target, hdrs, raw))

    yield {
        "gw": gw,
        "recorded": recorded,
        "call": call,
        "valid_key": valid_key,
        "revoked_key": revoked_key,
        "master_key": "master-dummy-secret",
        "db_file": db_file,
    }

    asyncio.run(primary_client.aclose())
    asyncio.run(aux_client.aclose())
    sys.modules.pop(mod_name, None)


def test_unauthenticated_blocked_no_upstream(gw_env):
    call = gw_env["call"]
    recorded = gw_env["recorded"]

    cases = [
        ("GET", "/metrics"),
        ("POST", "/metrics"),
        ("HEAD", "/metrics"),
        ("GET", "/docs"),
        ("POST", "/docs"),
        ("GET", "/openapi.json"),
        ("GET", "/redoc"),
        ("GET", "/metrics/sub"),
        ("POST", "/docs/sub"),
        ("GET", "/v1/models"),
        ("GET", "/v1/models/DeepSeek-V4.1-Flash"),
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/completions"),
        ("POST", "/v1/responses"),
        ("POST", "/v1/embeddings"),
        ("POST", "/flush_cache"),
        ("GET", "/get_model_info"),
    ]
    for method, target in cases:
        for extra in ({}, {"X-Route-Target": "aux"}):
            status, _, _ = call(method, target, headers=extra)
            assert status == 401, f"{method} {target} extra={extra} expected 401 got {status}"

    assert recorded == [], f"Unexpected upstream calls: {recorded}"


@pytest.mark.parametrize(
    "raw_target",
    [
        "/metrics/../v1/models",
        "/metrics/%2e%2e/v1/models",
        "/docs/%2e%2e/v1/chat/completions",
        "/docs/..%2fv1%2fchat%2fcompletions",
        "/openapi.json/%2e%2e/flush_cache",
        "/v1/chat/completions/..",
        "/v1/%2e/models",
        "//example.invalid/v1/models",
        "/v1/chat\\completions",
        "/v1/%5cchat",
        "/v1/chat%00completions",
    ],
)
def test_unsafe_paths_rejected_400(gw_env, raw_target: str):
    call = gw_env["call"]
    recorded = gw_env["recorded"]
    valid_hdr = {"Authorization": f"Bearer {gw_env['valid_key']}"}

    for hdrs in ({}, valid_hdr, {"X-Route-Target": "aux"}):
        status, _, _ = call("POST", raw_target, headers=hdrs)
        assert status == 400, f"target={raw_target!r} hdrs={hdrs} expected 400 got {status}"
        status_g, _, _ = call("GET", raw_target, headers=hdrs)
        assert status_g == 400, f"GET target={raw_target!r} expected 400 got {status_g}"

    assert recorded == [], f"Unexpected upstream calls: {recorded}"


def test_authenticated_non_allowlisted_and_wrong_methods(gw_env):
    call = gw_env["call"]
    recorded = gw_env["recorded"]
    hdr = {"Authorization": f"Bearer {gw_env['valid_key']}"}

    for method, target in [
        ("GET", "/metrics"),
        ("GET", "/docs"),
        ("GET", "/openapi.json"),
        ("GET", "/redoc"),
        ("POST", "/flush_cache"),
        ("GET", "/get_server_info"),
    ]:
        status, _, _ = call(method, target, headers=hdr)
        assert status == 404, f"{method} {target} expected 404 got {status}"

    for method, target in [
        ("GET", "/v1/chat/completions"),
        ("DELETE", "/v1/chat/completions"),
        ("PUT", "/v1/embeddings"),
    ]:
        status, _, _ = call(method, target, headers=hdr)
        assert status == 405, f"{method} {target} expected 405 got {status}"

    assert recorded == [], f"Unexpected upstream calls: {recorded}"


def test_standard_openai_endpoints_and_qwen4_thinking(gw_env):
    call = gw_env["call"]
    recorded = gw_env["recorded"]
    hdr = {"Authorization": f"Bearer {gw_env['valid_key']}"}

    # /v1/models merged list
    status, _, body = call("GET", "/v1/models", headers=hdr)
    assert status == 200
    ids = {item["id"] for item in json.loads(body)["data"]}
    assert {"DeepSeek-V4.1-Flash", "Qwen4-35B-A3B", "auto"} <= ids

    # /v1/models/{model_id}
    status, _, body = call("GET", "/v1/models/DeepSeek-V4.1-Flash", headers=hdr)
    assert status == 200 and json.loads(body)["id"] == "DeepSeek-V4.1-Flash"
    status, _, body = call("GET", "/v1/models/auto", headers=hdr)
    assert status == 200 and json.loads(body)["id"] == "auto"
    status, _, _ = call("GET", "/v1/models/nonexistent-model", headers=hdr)
    assert status == 404

    recorded.clear()

    # Primary chat completions
    status, resp_h, _ = call(
        "POST",
        "/v1/chat/completions",
        headers=hdr,
        json_body={
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert status == 200
    assert resp_h["x-gateway-upstream"] == "primary"
    assert recorded[-1]["url"] == "http://127.0.0.1:8700/v1/chat/completions"
    assert recorded[-1]["auth"] == "Bearer upstream-primary-dummy"

    # Aux Qwen4 chat completions with thinking normalization (top-level + ctk)
    for payload in (
        {
            "model": "Qwen4-35B-A3B",
            "thinking": {"type": "enabled"},
            "messages": [{"role": "user", "content": "hi"}],
        },
        {
            "model": "Qwen4-35B-A3B",
            "chat_template_kwargs": {"thinking": True},
            "messages": [{"role": "user", "content": "hi"}],
        },
    ):
        status, resp_h, _ = call(
            "POST", "/v1/chat/completions", headers=hdr, json_body=payload
        )
        assert status == 200
        assert resp_h["x-gateway-upstream"] == "aux"
        sent_req = recorded[-1]
        assert sent_req["url"] == "http://127.0.0.1:8701/v1/chat/completions"
        assert sent_req["auth"] == "Bearer upstream-aux-dummy"
        sent_json = json.loads(sent_req["body"])
        assert "thinking" not in sent_json
        assert sent_json["chat_template_kwargs"]["enable_thinking"] is True
        assert "thinking" not in sent_json["chat_template_kwargs"]

    # Other standard OpenAI endpoints
    for ep in ("/v1/completions", "/v1/responses", "/v1/embeddings"):
        status, _, _ = call(
            "POST",
            ep,
            headers=hdr,
            json_body={"model": "DeepSeek-V4.1-Flash", "input": "hello"},
        )
        assert status == 200, f"{ep} expected 200 got {status}"

    # Verify DB usage audit recorded all 6 forwarded calls
    with closing(sqlite3.connect(gw_env["db_file"])) as c:
        cnt = c.execute("SELECT COUNT(*) FROM usage").fetchone()[0]
    assert cnt == 6

    # Revoked key must be rejected
    rev_hdr = {"Authorization": f"Bearer {gw_env['revoked_key']}"}
    status, _, _ = call("GET", "/v1/models", headers=rev_hdr)
    assert status == 401
    status, _, _ = call(
        "POST",
        "/v1/chat/completions",
        headers=rev_hdr,
        json_body={"model": "DeepSeek-V4.1-Flash", "messages": []},
    )
    assert status == 401


def test_admin_and_health_hardening(gw_env):
    call = gw_env["call"]
    master_hdr = {"Authorization": f"Bearer {gw_env['master_key']}"}
    bad_hdr = {"Authorization": "Bearer wrong-master"}

    # Unauthenticated /health is minimal
    status, _, body = call("GET", "/health")
    assert status == 200
    assert json.loads(body) == {"status": "ok"}

    # Admin-authenticated /health returns details
    status, _, body = call("GET", "/health", headers=master_hdr)
    assert status == 200
    data = json.loads(body)
    assert "primary" in data and "aux" in data

    # /admin/ui disabled by default
    status, _, _ = call("GET", "/admin/ui")
    assert status == 404

    # Admin endpoints require master key
    for ep in ("/admin/keys", "/admin/stats", "/admin/routing"):
        s_none, _, _ = call("GET", ep)
        assert s_none == 401
        s_bad, _, _ = call("GET", ep, headers=bad_hdr)
        assert s_bad == 401
        s_ok, _, _ = call("GET", ep, headers=master_hdr)
        assert s_ok == 200
