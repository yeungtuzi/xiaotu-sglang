#!/usr/bin/env python3
"""Platform-agnostic prefix-sticky streaming OpenAI router for multi-instance SGLang.

Zero external dependencies (Python 3.10+ stdlib only). Designed to front N homogeneous
SGLang replicas (e.g., 2x TP4 qfn-mxfp4 on 8x MTT S5000, or multi-instance CUDA/MUSA
deployments) with:
  - Cumulative BLAKE2b prefix-sticky routing that skips leading `system`/`developer`
    messages (preventing concurrent agents with identical system prompts from hotspotting
    one replica) while salting `tools` into the initial digest.
  - Least-loaded / max-skew fallback (`max_skew`, `max_inflight`) and automatic failover.
  - Single-flight + stale-while-revalidate health probing (eliminates thundering-herd
    stalls on TTL expiry) with automatic LRU reset on backend topology changes.
  - True chunk-by-chunk SSE streaming (`read1(65536)` + `flush()`) and newline-buffered
    model-name rewriting (`LineBufferedModelRewriter`) with `request_queue_size=256`.

Example:
    python3 deploy/sticky_router.py --host 0.0.0.0 --port 8000 \\
        --backends 127.0.0.1:31004,127.0.0.1:31005 --max-inflight 16 --max-skew 8
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Callable, Iterable, Sequence
from urllib.parse import urlsplit

ROUTABLE_PATHS = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
}
SYSTEM_ROLES = {"system", "developer"}
HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "content-length",
}
MAX_BODY_BYTES = 64 * 1024 * 1024


def normalize_backend(spec: str | int, default_host: str = "127.0.0.1") -> tuple[str, str, int]:
    """Parse `'host:port'` or `'port'` into `(canonical_str, host, port)`."""
    if isinstance(spec, int):
        if spec <= 0 or spec > 65535:
            raise ValueError(f"invalid backend port: {spec}")
        return f"{default_host}:{spec}", default_host, spec
    raw = str(spec).strip()
    if not raw:
        raise ValueError("empty backend specification")
    if "://" in raw:
        parsed = urlsplit(raw)
        host = parsed.hostname or default_host
        port = parsed.port
        if port is None:
            raise ValueError(f"backend URL missing port: {spec!r}")
        return f"{host}:{port}", host, int(port)
    if ":" in raw:
        host, port_s = raw.rsplit(":", 1)
        host = host.strip("[]") or default_host
        port = int(port_s)
    else:
        host = default_host
        port = int(raw)
    if port <= 0 or port > 65535:
        raise ValueError(f"invalid backend port in {spec!r}")
    return f"{host}:{port}", host, port


def _canonical_bytes(value) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _step_hash(prev: bytes, payload: bytes) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(prev)
    h.update(b"\x00")
    h.update(payload)
    return h.digest()


def extract_prefix_hashes(payload: dict | None, path: str) -> list[bytes]:
    """Extract cumulative BLAKE2b prefix hashes for multi-turn sticky routing.

    Skips leading `system`/`developer` roles so concurrent agents sharing a system prompt
    distribute evenly across backends, while salting `tools` into the initial digest.
    """
    if not isinstance(payload, dict):
        return []

    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        tools = payload.get("tools")
        digest = _step_hash(b"chat:v1", _canonical_bytes(tools) if tools is not None else b"")
        eligible: list[bytes] = []
        seen_non_system = False
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "")
            norm = {"role": role, "content": msg.get("content")}
            for opt_key in ("name", "tool_call_id", "tool_calls"):
                if msg.get(opt_key) is not None:
                    norm[opt_key] = msg.get(opt_key)
            digest = _step_hash(digest, _canonical_bytes(norm))
            if role.lower() not in SYSTEM_ROLES:
                seen_non_system = True
            if seen_non_system:
                eligible.append(digest)
        return eligible

    prompt = payload.get("prompt")
    if prompt is None and path == "/v1/responses":
        prompt = payload.get("input")

    if isinstance(prompt, list) and prompt and all(isinstance(x, dict) for x in prompt[:4]):
        tools = payload.get("tools")
        digest = _step_hash(b"resp:v1", _canonical_bytes(tools) if tools is not None else b"")
        eligible = []
        seen_non_system = False
        for item in prompt[:64]:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").lower()
            digest = _step_hash(digest, _canonical_bytes(item))
            if role not in SYSTEM_ROLES:
                seen_non_system = True
            if seen_non_system:
                eligible.append(digest)
        return eligible

    if isinstance(prompt, str) and len(prompt) >= 256:
        step = 4096
        digest = b"prompt:str:v1"
        eligible = []
        for start in range(0, len(prompt), step):
            digest = _step_hash(digest, prompt[start : start + step].encode("utf-8", "replace"))
            eligible.append(digest)
        return eligible

    if isinstance(prompt, list) and prompt and all(isinstance(x, int) for x in prompt[:16]):
        if len(prompt) < 64:
            return []
        step = 1024
        digest = b"prompt:ids:v1"
        eligible = []
        for start in range(0, len(prompt), step):
            digest = _step_hash(digest, _canonical_bytes(prompt[start : start + step]))
            eligible.append(digest)
        return eligible

    return []


@dataclass
class RouteLease:
    index: int | None
    backend: str | None
    host: str | None
    port: int | None
    reason: str
    hashes: list[bytes] = field(default_factory=list)
    est_tokens: int = 1
    tracked: bool = False
    released: bool = False


class PrefixStickyRouter:
    """Thread-safe longest-prefix LRU sticky router with skew protection and failover."""

    def __init__(
        self,
        backends: Sequence[str | int],
        *,
        max_entries: int = 100_000,
        ttl_s: float = 7200.0,
        max_inflight: int = 16,
        max_skew: int = 8,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not backends:
            raise ValueError("at least one backend is required")
        parsed = [normalize_backend(b) for b in backends]
        self.backends: tuple[str, ...] = tuple(item[0] for item in parsed)
        self._endpoints: tuple[tuple[str, int], ...] = tuple((item[1], item[2]) for item in parsed)
        self.dp_size = len(self.backends)
        self.max_entries = int(max_entries)
        self.ttl_s = float(ttl_s)
        self.max_inflight = int(max_inflight)
        self.max_skew = int(max_skew)
        self._clock = clock
        self._lock = threading.Lock()
        self._lru: OrderedDict[bytes, tuple[int, float]] = OrderedDict()
        self._inflight_reqs = [0] * self.dp_size
        self._inflight_tokens = [0] * self.dp_size
        self._rr_cursor = 0
        self._hits = 0
        self._misses = 0
        self._overload_fallbacks = 0
        self._failovers = 0
        self._resets = 0

    def reset(self) -> None:
        """Clear stale prefix entries when backend topology or process state changes."""
        with self._lock:
            self._lru.clear()
            self._rr_cursor = 0
            self._resets += 1

    def _pick_least_loaded_locked(self, healthy_indices: list[int]) -> int:
        n = len(healthy_indices)
        start = self._rr_cursor % n
        best_idx = healthy_indices[start]
        best_key = (self._inflight_reqs[best_idx], self._inflight_tokens[best_idx], 0)
        for offset in range(1, n):
            idx = healthy_indices[(start + offset) % n]
            key = (self._inflight_reqs[idx], self._inflight_tokens[idx], offset)
            if key < best_key:
                best_key = key
                best_idx = idx
        self._rr_cursor = (self._rr_cursor + 1) % max(1, n)
        return best_idx

    def _lookup_longest_locked(self, hashes: list[bytes], now: float) -> int | None:
        for h in reversed(hashes):
            entry = self._lru.get(h)
            if entry is None:
                continue
            idx, ts = entry
            if now - ts > self.ttl_s:
                del self._lru[h]
                continue
            if 0 <= idx < self.dp_size:
                self._lru.move_to_end(h)
                return idx
        return None

    def _record_hashes_locked(self, hashes: list[bytes], idx: int, now: float) -> None:
        if not hashes or not (0 <= idx < self.dp_size):
            return
        for h in hashes:
            self._lru[h] = (idx, now)
            self._lru.move_to_end(h)
        while len(self._lru) > self.max_entries:
            self._lru.popitem(last=False)

    def acquire(
        self,
        path: str,
        payload: dict | None,
        *,
        healthy_backends: Iterable[str | int] | None = None,
        raw_len: int = 0,
    ) -> RouteLease:
        if healthy_backends is None:
            healthy_indices = list(range(self.dp_size))
        else:
            healthy_set: set[str] = set()
            for item in healthy_backends:
                try:
                    canon, _, _ = normalize_backend(item)
                    healthy_set.add(canon)
                except ValueError:
                    continue
            healthy_indices = [i for i, b in enumerate(self.backends) if b in healthy_set]

        if not healthy_indices:
            return RouteLease(index=None, backend=None, host=None, port=None, reason="no_healthy_backend")

        if path not in ROUTABLE_PATHS:
            idx = healthy_indices[0]
            host, port = self._endpoints[idx]
            return RouteLease(
                index=idx,
                backend=self.backends[idx],
                host=host,
                port=port,
                reason="passthrough",
            )

        est_tokens = max(1, int(raw_len) // 4) if raw_len > 0 else 1
        hashes = extract_prefix_hashes(payload, path)
        now = self._clock()

        with self._lock:
            hit_idx = self._lookup_longest_locked(hashes, now)
            if hit_idx is not None:
                if hit_idx not in healthy_indices:
                    idx = self._pick_least_loaded_locked(healthy_indices)
                    reason = "failover"
                    self._failovers += 1
                else:
                    min_reqs = min(self._inflight_reqs[i] for i in healthy_indices)
                    overloaded = (
                        self._inflight_reqs[hit_idx] >= self.max_inflight
                        or (self._inflight_reqs[hit_idx] - min_reqs) >= self.max_skew
                    )
                    if overloaded:
                        idx = self._pick_least_loaded_locked(healthy_indices)
                        reason = "overload_fallback"
                        self._overload_fallbacks += 1
                    else:
                        idx = hit_idx
                        reason = "sticky_hit"
                        self._hits += 1
            else:
                idx = self._pick_least_loaded_locked(healthy_indices)
                reason = "prefix_miss" if hashes else "least_loaded"
                self._misses += 1

            self._inflight_reqs[idx] += 1
            self._inflight_tokens[idx] += est_tokens
            host, port = self._endpoints[idx]
            return RouteLease(
                index=idx,
                backend=self.backends[idx],
                host=host,
                port=port,
                reason=reason,
                hashes=hashes,
                est_tokens=est_tokens,
                tracked=True,
            )

    def release(self, lease: RouteLease, *, success: bool = True) -> None:
        if lease.released or lease.index is None:
            return
        lease.released = True
        with self._lock:
            if lease.tracked and 0 <= lease.index < self.dp_size:
                self._inflight_reqs[lease.index] = max(0, self._inflight_reqs[lease.index] - 1)
                self._inflight_tokens[lease.index] = max(
                    0, self._inflight_tokens[lease.index] - lease.est_tokens
                )
            if success and lease.hashes:
                self._record_hashes_locked(lease.hashes, lease.index, self._clock())

    def stats(self) -> dict:
        with self._lock:
            total = self._hits + self._misses + self._overload_fallbacks + self._failovers
            return {
                "backends": list(self.backends),
                "hits": self._hits,
                "misses": self._misses,
                "overload_fallbacks": self._overload_fallbacks,
                "failovers": self._failovers,
                "resets": self._resets,
                "sticky_hit_rate_pct": round((self._hits / total * 100.0) if total else 0.0, 2),
                "lru_entries": len(self._lru),
                "inflight_reqs": list(self._inflight_reqs),
                "inflight_tokens": list(self._inflight_tokens),
                "max_inflight": self.max_inflight,
                "max_skew": self.max_skew,
            }


class LineBufferedModelRewriter:
    """Newline-buffered SSE/JSON model-name rewriter safe across arbitrary TCP splits."""

    def __init__(self, upstream_model: str, client_model: str):
        self.upstream_model = upstream_model
        self.client_model = client_model
        self.active = bool(upstream_model and client_model and upstream_model != client_model)
        self._buf = b""

    def feed(self, chunk: bytes) -> bytes:
        if not self.active or not chunk:
            return chunk
        self._buf += chunk
        if b"\n" not in self._buf:
            return b""
        head, self._buf = self._buf.rsplit(b"\n", 1)
        return rewrite_response_model(head + b"\n", self.upstream_model, self.client_model)

    def flush(self) -> bytes:
        if not self.active or not self._buf:
            return b""
        rem = self._buf
        self._buf = b""
        return rewrite_response_model(rem, self.upstream_model, self.client_model)


def rewrite_request_model_alias(
    body: bytes | None,
    payload: dict | None,
    upstream_model: str,
    aliases: tuple[str, ...] = (),
) -> tuple[bytes | None, str]:
    """Map an accepted client model alias to the backend's advertised model ID."""
    if not body or not isinstance(payload, dict):
        return body, ""
    req_model = str(payload.get("model") or "")
    if not upstream_model or not req_model or req_model == upstream_model:
        return body, req_model
    if not aliases or (req_model in aliases and (upstream_model in aliases or len(aliases) > 0)):
        updated = dict(payload)
        updated["model"] = upstream_model
        return json.dumps(updated, ensure_ascii=False).encode("utf-8"), req_model
    return body, req_model


def rewrite_response_model(
    raw_body: bytes,
    upstream_model: str,
    client_model: str,
) -> bytes:
    """Restore the client's requested model alias inside JSON or SSE payloads."""
    if not raw_body or not upstream_model or not client_model or upstream_model == client_model:
        return raw_body
    src = f'"model":"{upstream_model}"'.encode("utf-8")
    src_sp = f'"model": "{upstream_model}"'.encode("utf-8")
    dst = f'"model":"{client_model}"'.encode("utf-8")
    dst_sp = f'"model": "{client_model}"'.encode("utf-8")
    return raw_body.replace(src, dst).replace(src_sp, dst_sp)


def augment_models_payload(raw_body: bytes, aliases: Sequence[str] = ()) -> bytes:
    """Append configured aliases to `/v1/models` JSON response if missing."""
    if not aliases:
        return raw_body
    try:
        data = json.loads(raw_body)
    except ValueError:
        return raw_body
    if not isinstance(data, dict) or not isinstance(data.get("data"), list) or not data["data"]:
        return raw_body
    existing_ids = {str(item.get("id")) for item in data["data"] if isinstance(item, dict)}
    template = next((item for item in data["data"] if isinstance(item, dict)), None)
    if template is None:
        return raw_body
    changed = False
    for alias in aliases:
        if alias and alias not in existing_ids:
            clone = dict(template)
            clone["id"] = alias
            data["data"].append(clone)
            existing_ids.add(alias)
            changed = True
    primary = aliases[0]
    if primary and isinstance(data["data"][0], dict) and data["data"][0].get("id") != primary:
        data["data"].sort(key=lambda item: 0 if isinstance(item, dict) and item.get("id") == primary else 1)
        changed = True
    return json.dumps(data, ensure_ascii=False).encode("utf-8") if changed else raw_body


class SingleFlightHealthProbe:
    """Single-flight + stale-while-revalidate backend health probe."""

    def __init__(
        self,
        backends: Sequence[str | int],
        *,
        probe_path: str = "/v1/models",
        api_key: str | None = None,
        cache_ttl_s: float = 3.0,
        timeout_s: float = 2.0,
        clock: Callable[[], float] = time.monotonic,
        probe_fn: Callable[[str, int], tuple[bool, str]] | None = None,
    ):
        parsed = [normalize_backend(b) for b in backends]
        self.backends: tuple[str, ...] = tuple(item[0] for item in parsed)
        self._endpoints: tuple[tuple[str, int], ...] = tuple((item[1], item[2]) for item in parsed)
        self.probe_path = probe_path
        self.api_key = api_key
        self.cache_ttl_s = float(cache_ttl_s)
        self.timeout_s = float(timeout_s)
        self._clock = clock
        self._probe_fn = probe_fn
        self._lock = threading.Lock()
        self._probe_lock = threading.Lock()
        self._refreshing = False
        self._cached_at = 0.0
        self._cached: dict | None = None
        self._last_live_set: tuple[str, ...] | None = None
        self._callbacks: list[Callable[[], None]] = []
        self.probe_count = 0

    def on_topology_change(self, callback: Callable[[], None]) -> None:
        """Register callback invoked whenever the healthy backend tuple changes."""
        with self._lock:
            self._callbacks.append(callback)

    def invalidate(self) -> None:
        """Force the next `snapshot()` call to synchronously refresh health."""
        with self._lock:
            self._cached = None
            self._cached_at = 0.0

    def _http_probe(self, host: str, port: int) -> tuple[bool, str]:
        headers = {"Connection": "close"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        conn = http.client.HTTPConnection(host, port, timeout=self.timeout_s)
        try:
            conn.request("GET", self.probe_path, headers=headers)
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                return False, ""
            model_id = ""
            try:
                parsed = json.loads(body)
                data = parsed.get("data") or []
                if data and isinstance(data[0], dict):
                    model_id = str(data[0].get("id") or "")
            except ValueError:
                pass
            return True, model_id
        except OSError:
            return False, ""
        except http.client.HTTPException:
            return False, ""
        finally:
            conn.close()

    def _probe_all_once(self) -> tuple[dict, list[Callable[[], None]]]:
        fn = self._probe_fn or self._http_probe
        healthy: list[str] = []
        models: dict[str, str] = {}
        for canon, (host, port) in zip(self.backends, self._endpoints):
            ok, model_id = fn(host, port)
            if ok:
                healthy.append(canon)
                if model_id:
                    models[canon] = model_id
        healthy_tuple = tuple(healthy)
        advertised = next(iter(models.values()), "")
        snap = {
            "healthy_backends": list(healthy_tuple),
            "backend_models": models,
            "advertised_model": advertised,
            "checked_at": self._clock(),
        }
        callbacks_to_fire: list[Callable[[], None]] = []
        with self._lock:
            self.probe_count += 1
            if self._last_live_set is not None and healthy_tuple != self._last_live_set:
                callbacks_to_fire = list(self._callbacks)
            self._last_live_set = healthy_tuple
            self._cached = snap
            self._cached_at = snap["checked_at"]
            self._refreshing = False
        return snap, callbacks_to_fire

    def snapshot(self) -> dict:
        now = self._clock()
        with self._lock:
            cached = self._cached
            if cached is not None and (now - self._cached_at) < self.cache_ttl_s:
                return dict(cached)
            # Stale-while-revalidate: if another thread is already probing and we have
            # a cached snapshot, return stale immediately without blocking concurrent callers.
            if cached is not None and self._refreshing:
                return dict(cached)
            if cached is not None:
                self._refreshing = True
                i_am_refresher = True
            else:
                i_am_refresher = False

        if not i_am_refresher:
            with self._probe_lock:
                with self._lock:
                    cached = self._cached
                    if cached is not None and (self._clock() - self._cached_at) < self.cache_ttl_s:
                        return dict(cached)
                    self._refreshing = True
                try:
                    snap, cbs = self._probe_all_once()
                except Exception:
                    with self._lock:
                        self._refreshing = False
                    raise
        else:
            with self._probe_lock:
                try:
                    snap, cbs = self._probe_all_once()
                except Exception:
                    with self._lock:
                        self._refreshing = False
                    raise

        for cb in cbs:
            cb()
        return dict(snap)

    def healthy_backends(self) -> list[str]:
        return list(self.snapshot()["healthy_backends"])


class StreamingRouterHTTPServer(ThreadingHTTPServer):
    request_queue_size = 256
    daemon_threads = True
    allow_reuse_address = True


def _load_secret(inline_val: str | None, file_path: str | None, env_var: str) -> str | None:
    if inline_val:
        return inline_val.strip()
    if file_path:
        return Path(file_path).read_text(encoding="utf-8").strip()
    env_val = os.environ.get(env_var, "").strip()
    return env_val or None


def make_router_handler(
    probe: SingleFlightHealthProbe,
    router: PrefixStickyRouter,
    *,
    api_key: str | None = None,
    upstream_api_key: str | None = None,
    model_aliases: tuple[str, ...] = (),
    upstream_timeout_s: float = 1800.0,
    connect_timeout_s: float = 15.0,
):
    """Build an HTTP handler supporting SSE chunked forwarding, sticky routing, and failover."""

    class RouterHandler(BaseHTTPRequestHandler):
        server_version = "XiaotuStickyRouter/1.0"
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # pragma: no cover
            return

        def _send_json(self, status: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            auth = self.headers.get("Authorization", "")
            token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            if not token:
                token = self.headers.get("x-api-key", "").strip()
            if token and hmac.compare_digest(token, api_key):
                return True
            self._send_json(401, {"error": {"message": "Unauthorized", "type": "auth_error"}})
            return False

        def _read_body(self) -> bytes:
            raw_len = self.headers.get("Content-Length")
            if not raw_len:
                return b""
            length = int(raw_len)
            if length < 0 or length > MAX_BODY_BYTES:
                raise ValueError(f"invalid Content-Length: {length}")
            return self.rfile.read(length) if length > 0 else b""

        def _forward_headers(self, body_len: int) -> dict[str, str]:
            out: dict[str, str] = {}
            for k, v in self.headers.items():
                kl = k.lower()
                if kl in HOP_HEADERS or kl in ("host", "authorization", "x-api-key"):
                    continue
                out[k] = v
            if upstream_api_key:
                out["Authorization"] = f"Bearer {upstream_api_key}"
            if body_len > 0:
                out["Content-Length"] = str(body_len)
            out["Connection"] = "close"
            return out

        def _handle(self, method: str) -> None:
            parsed = urlsplit(self.path)
            path = parsed.path

            if method == "GET" and path == "/health":
                snap = probe.snapshot()
                ok = bool(snap["healthy_backends"])
                self._send_json(200 if ok else 503, {"status": "ok" if ok else "unhealthy", **snap})
                return

            if not self._check_auth():
                return

            if method == "GET" and path == "/router/stats":
                self._send_json(200, {"router": router.stats(), "probe": probe.snapshot()})
                return

            try:
                raw_body = self._read_body()
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return

            payload = None
            if raw_body and "json" in self.headers.get("Content-Type", "application/json").lower():
                try:
                    payload = json.loads(raw_body)
                except ValueError:
                    payload = None

            snap = probe.snapshot()
            healthy = list(snap["healthy_backends"])
            if not healthy:
                self._send_json(503, {"error": {"message": "No healthy backend available", "type": "service_unavailable"}})
                return

            lease = router.acquire(path, payload, healthy_backends=healthy, raw_len=len(raw_body))
            if lease.backend is None or lease.host is None or lease.port is None:
                self._send_json(503, {"error": {"message": "No healthy backend available", "type": "service_unavailable"}})
                return

            upstream_model = snap["backend_models"].get(lease.backend) or snap["advertised_model"]
            fwd_body, client_model = rewrite_request_model_alias(
                raw_body, payload, upstream_model, aliases=model_aliases
            )
            send_bytes = fwd_body or b""
            fwd_headers = self._forward_headers(len(send_bytes))

            conn = None
            resp = None
            attempts = 0
            excluded: set[str] = set()
            while attempts < 2:
                attempts += 1
                assert lease.host is not None and lease.port is not None and lease.backend is not None
                conn = http.client.HTTPConnection(lease.host, lease.port, timeout=connect_timeout_s)
                try:
                    conn.request(method, self.path, body=send_bytes if send_bytes else None, headers=fwd_headers)
                    if conn.sock is not None:
                        conn.sock.settimeout(upstream_timeout_s)
                    resp = conn.getresponse()
                    break
                except (OSError, http.client.HTTPException):
                    conn.close()
                    conn = None
                    excluded.add(lease.backend)
                    router.release(lease, success=False)
                    if attempts >= 2:
                        self._send_json(
                            502,
                            {"error": {"message": "Upstream connection failed", "type": "bad_gateway"}},
                        )
                        return
                    probe.invalidate()
                    fresh_healthy = [b for b in probe.healthy_backends() if b not in excluded]
                    if not fresh_healthy:
                        self._send_json(
                            503,
                            {"error": {"message": "No healthy backend after failover", "type": "service_unavailable"}},
                        )
                        return
                    lease = router.acquire(
                        path, payload, healthy_backends=fresh_healthy, raw_len=len(raw_body)
                    )
                    if lease.backend is None:
                        self._send_json(
                            503,
                            {"error": {"message": "No healthy backend available", "type": "service_unavailable"}},
                        )
                        return
                    snap = probe.snapshot()
                    upstream_model = snap["backend_models"].get(lease.backend) or snap["advertised_model"]
                    fwd_body, client_model = rewrite_request_model_alias(
                        raw_body, payload, upstream_model, aliases=model_aliases
                    )
                    send_bytes = fwd_body or b""
                    fwd_headers = self._forward_headers(len(send_bytes))

            assert resp is not None and conn is not None
            success = False
            try:
                ctype = resp.getheader("Content-Type", "")
                is_sse = "text/event-stream" in ctype.lower()
                if is_sse:
                    self.send_response(resp.status, resp.reason)
                    for hk, hv in resp.getheaders():
                        if hk.lower() in HOP_HEADERS:
                            continue
                        self.send_header(hk, hv)
                    self.send_header("X-Router-Backend", str(lease.backend))
                    self.send_header("X-Router-Reason", lease.reason)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    rewriter = LineBufferedModelRewriter(upstream_model, client_model)
                    while True:
                        chunk = resp.read1(65536)
                        if not chunk:
                            break
                        out = rewriter.feed(chunk)
                        if out:
                            self.wfile.write(out)
                            self.wfile.flush()
                    tail = rewriter.flush()
                    if tail:
                        self.wfile.write(tail)
                        self.wfile.flush()
                    success = resp.status < 500
                else:
                    body = resp.read()
                    if path == "/v1/models" and resp.status == 200 and model_aliases:
                        body = augment_models_payload(body, model_aliases)
                    elif client_model and upstream_model:
                        body = rewrite_response_model(body, upstream_model, client_model)
                    self.send_response(resp.status, resp.reason)
                    for hk, hv in resp.getheaders():
                        if hk.lower() in HOP_HEADERS:
                            continue
                        self.send_header(hk, hv)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("X-Router-Backend", str(lease.backend))
                    self.send_header("X-Router-Reason", lease.reason)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if body:
                        self.wfile.write(body)
                    self.wfile.flush()
                    success = resp.status < 500
            finally:
                conn.close()
                router.release(lease, success=success)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def do_DELETE(self) -> None:  # noqa: N802
            self._handle("DELETE")

    return RouterHandler


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prefix-sticky streaming OpenAI router for multi-instance SGLang.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Listen port (default: 8000)")
    parser.add_argument("--backends", required=True, help="Comma-separated host:port or port list")
    parser.add_argument("--max-inflight", type=int, default=16, help="Soft inflight cap per backend")
    parser.add_argument("--max-skew", type=int, default=8, help="Max inflight skew before fallback")
    parser.add_argument("--ttl-s", type=float, default=7200.0, help="Prefix LRU entry TTL (s)")
    parser.add_argument("--probe-ttl-s", type=float, default=3.0, help="Health probe cache TTL (s)")
    parser.add_argument("--model-aliases", default="", help="Comma-separated model aliases to preserve/advertise")
    parser.add_argument("--api-key", default=None, help="Inbound API key")
    parser.add_argument("--api-key-file", default=None, help="File containing inbound API key")
    parser.add_argument("--upstream-api-key", default=None, help="Upstream API key")
    parser.add_argument("--upstream-api-key-file", default=None, help="File containing upstream API key")
    args = parser.parse_args(argv)

    backends = [x.strip() for x in args.backends.split(",") if x.strip()]
    aliases = tuple(x.strip() for x in args.model_aliases.split(",") if x.strip())
    inbound_key = _load_secret(args.api_key, args.api_key_file, "XTS_ROUTER_API_KEY")
    upstream_key = _load_secret(args.upstream_api_key, args.upstream_api_key_file, "XTS_UPSTREAM_API_KEY")

    router = PrefixStickyRouter(
        backends,
        ttl_s=args.ttl_s,
        max_inflight=args.max_inflight,
        max_skew=args.max_skew,
    )
    probe = SingleFlightHealthProbe(
        backends,
        api_key=upstream_key,
        cache_ttl_s=args.probe_ttl_s,
    )
    probe.on_topology_change(router.reset)
    handler_cls = make_router_handler(
        probe,
        router,
        api_key=inbound_key,
        upstream_api_key=upstream_key,
        model_aliases=aliases,
    )
    server = StreamingRouterHTTPServer((args.host, args.port), handler_cls)
    print(f"[sticky_router] listening on {args.host}:{args.port} -> {router.backends}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
