"""Client-side verification — the §6 nine-step algorithm, §10bis attribution,
and §16 signature-policy / strip-detection hooks.

Input (§6): request body bytes ``B``, response body ``R``, outermost envelope
``E0``, trust store (registry key bindings), replay cache ``C``. Any failed
step rejects ("任何一步失败都不得放行").

This is the Python reference verifier. The DSH plugin (M2) is an independent
implementation; both must run the same protocol vectors and emit identical
§9 codes, so the codes here are the interoperability contract.

Severity model (protocol §9): only ``deployment_unknown`` is 🟡 (degraded —
"cannot vouch for this origin"); every other failure code is 🔴 (hard reject).
"""

from __future__ import annotations

import time as _time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

try:  # in-package import
    from .envelope import (
        MAX_DEPTH,
        ROLE_ORIGIN,
        parse_parent,
        resolve_hash_mode,
        validate_envelope,
    )
    from .errors import (
        ERR_CHAIN_HASH_MISMATCH,
        ERR_CHAIN_MISMATCH,
        ERR_CHAIN_TRUNCATED,
        ERR_DEPLOYMENT_UNKNOWN,
        ERR_ORIGIN_MISSING,
        ERR_POLICY_VIOLATION,
        ERR_REQUEST_MISMATCH,
        ERR_STALE,
        SignatureError,
    )
    from .hashing import sha256_hex
    from .registry import Registry
    from .sealing import response_hash
    from .signing import verify_envelope
except ImportError:  # standalone (tests put the module dir on sys.path)
    from envelope import (
        MAX_DEPTH,
        ROLE_ORIGIN,
        parse_parent,
        resolve_hash_mode,
        validate_envelope,
    )
    from errors import (
        ERR_CHAIN_HASH_MISMATCH,
        ERR_CHAIN_MISMATCH,
        ERR_CHAIN_TRUNCATED,
        ERR_DEPLOYMENT_UNKNOWN,
        ERR_ORIGIN_MISSING,
        ERR_POLICY_VIOLATION,
        ERR_REQUEST_MISMATCH,
        ERR_STALE,
        SignatureError,
    )
    from hashing import sha256_hex
    from registry import Registry
    from sealing import response_hash
    from signing import verify_envelope

TIME_WINDOW_SECONDS = 300  # §6 step 7b: issued_at ∈ [now-300, now+300]


# --- result types (§15 chain display) ---------------------------------------

@dataclass
class LayerCheck:
    """Per-layer check outcomes (§15): each is pass/fail/warn/skip."""

    registry: str = "skip"
    time: str = "skip"
    replay: str = "skip"
    signature: str = "skip"


@dataclass
class LayerResult:
    index: int  # 0 = outermost (closest to client), k = origin
    role: str
    deployment_id: str
    key_id: str
    model: str
    requested_model: Optional[str]
    issued_at: int
    checks: LayerCheck
    status: str  # pass / warn / fail
    error_code: Optional[str] = None
    error_message: str = ""


@dataclass
class Attribution:
    """§10bis evidence (NOT a verdict). Final responsibility needs audit anchor."""

    verdict: str  # origin / relay / unattributable
    evidence: str
    matches: list  # match_i = (E_i.response_hash == H), per layer
    boundary: Optional[int] = None  # j = max{i : match_i}


@dataclass
class VerificationResult:
    status: str  # valid / degraded / invalid
    severity: str  # green / yellow / red
    code: Optional[str]  # §9 code, if not valid
    message: str
    depth: int  # number of envelopes in the chain
    response_hash: Optional[str]  # H = response_hash(R)
    layers: list = field(default_factory=list)  # list[LayerResult], outermost first
    attribution: Optional[Attribution] = None


# --- chain expansion ---------------------------------------------------------

def expand_chain(outermost: dict, *, max_depth: int = MAX_DEPTH) -> list:
    """Walk ``parent`` links → ``[E0, E1, ..., Ek]`` (outermost first).

    Raises ``depth_exceeded`` if the chain is longer than ``max_depth``
    envelopes, or ``invalid_envelope`` on a malformed / non-string parent.
    """
    chain = []
    current = outermost
    while True:
        if not isinstance(current, dict):
            raise SignatureError(
                "invalid_envelope", "envelope in chain is not a JSON object"
            )
        chain.append(current)
        if len(chain) > max_depth:
            raise SignatureError(
                "depth_exceeded", f"chain exceeds {max_depth} envelopes"
            )
        if "parent" not in current:
            break  # innermost reached
        parent = current["parent"]
        if not isinstance(parent, str):
            raise SignatureError(
                "invalid_envelope", "parent must be a canonicalized string"
            )
        current = parse_parent(parent)  # raises invalid_envelope on bad JSON
    return chain


# --- §10bis attribution ------------------------------------------------------

def _attribute(chain: list, response_hash_value: str, matches: list) -> Attribution:
    """Compute §10bis attribution evidence from per-layer hash matches.

    ``matches[i] ⇔ chain[i].response_hash == H``. A compliant chain is all
    true. Per G27, without an audit anchor the boundary case degrades to
    "不可归因" rather than emitting a responsibility interval.
    """
    if all(matches):
        return Attribution(
            verdict="origin",
            evidence=(
                "内容就是 origin 签发的内容 → 证据指向 origin"
                "［责任认定需审计锚定］"
            ),
            matches=matches,
            boundary=None,
        )
    if any(matches):
        j = max(i for i, matched in enumerate(matches) if matched)
        envelope = chain[j]
        child = envelope.get("child_hash")
        signed = envelope.get("response_hash")
        if child is not None and child != signed:
            evidence = (
                f"第 {j} 层 child_hash 与其 response_hash 不符——该层签名覆盖了"
                f"与其所收不同的内容 → 证据指向第 {j} 层（relay）［需审计锚定］"
            )
        else:
            evidence = (
                f"第 {j} 层哈希与最终内容一致、内层不符 → 证据指向第 {j} 层"
                f"（relay）［需审计锚定；若该层保留旧哈希则边界情形不可归因，需审计］"
            )
        return Attribution(verdict="relay", evidence=evidence, matches=matches, boundary=j)
    return Attribution(
        verdict="unattributable",
        evidence="内容未被任何信封覆盖 → 不可归因（内容不可信）",
        matches=matches,
        boundary=None,
    )


# --- §6 step 7: per-layer checks --------------------------------------------

def _verify_layers(
    chain: list,
    registry: "Registry",
    replay_cache: Optional[set],
    now: Optional[datetime],
):
    """Run §6 step 7 (key/time/replay/signature) over every layer.

    Returns ``(layer_results, fatal, degraded, seen_pairs)`` where ``fatal`` is
    the first 🔴 ``SignatureError`` (or None), ``degraded`` flags a 🟡
    ``deployment_unknown``, and ``seen_pairs`` are ``(key_id, nonce)`` pairs to
    record on success.
    """
    now_ts = int(now.timestamp()) if now is not None else int(_time.time())
    last_index = len(chain) - 1
    results = []
    fatal: Optional[SignatureError] = None
    degraded = False
    seen_pairs = []

    for index, envelope in enumerate(chain):
        role = envelope.get("role")
        deployment_id = envelope.get("deployment_id")
        key_id = envelope.get("key_id")
        alg = envelope.get("alg")
        nonce = envelope.get("nonce")
        issued_at = envelope.get("issued_at")
        checks = LayerCheck()
        status = "pass"
        error_code: Optional[str] = None
        error_message = ""

        def _fail(code: str, message: str, check_field: str):
            nonlocal status, error_code, error_message, fatal
            setattr(checks, check_field, "fail")
            status = "fail"
            error_code = code
            error_message = message
            if fatal is None:
                fatal = SignatureError(code, message)

        # 7a — registry key binding (deployment_id → key_id → SPKI).
        public_key = None
        try:
            key_record = registry.lookup_key(
                deployment_id, key_id, role=role, alg=alg, now=now
            )
            public_key = registry.get_public_key(key_record)
            checks.registry = "pass"
        except SignatureError as exc:
            if exc.code == ERR_DEPLOYMENT_UNKNOWN:
                # 🟡 degraded: deployment absent from trust store; cannot verify.
                checks.registry = "warn"
                status = "warn"
                error_code = ERR_DEPLOYMENT_UNKNOWN
                error_message = exc.message
                degraded = True
            else:
                _fail(exc.code, exc.message, "registry")

        # 7b — time window + chain monotonicity (E_i ≥ E_{i+1}, outer ≥ inner).
        if status != "fail":
            if not (now_ts - TIME_WINDOW_SECONDS
                    <= issued_at <= now_ts + TIME_WINDOW_SECONDS):
                _fail(
                    ERR_STALE,
                    f"layer {index} issued_at {issued_at} outside "
                    f"[{now_ts - TIME_WINDOW_SECONDS}, {now_ts + TIME_WINDOW_SECONDS}]",
                    "time",
                )
            elif index < last_index and issued_at < chain[index + 1]["issued_at"]:
                _fail(
                    ERR_STALE,
                    f"layer {index} issued_at {issued_at} < inner layer "
                    f"{index + 1} ({chain[index + 1]['issued_at']}) — not monotonic",
                    "time",
                )
            else:
                checks.time = "pass"

        # 7c — replay cache, scope (key_id, nonce) (§5.1).
        if status != "fail":
            if replay_cache is not None:
                pair = (key_id, nonce)
                if pair in replay_cache:
                    _fail("replay", f"(key_id, nonce) {pair} already seen", "replay")
                else:
                    checks.replay = "pass"
                    seen_pairs.append(pair)
            else:
                checks.replay = "skip"

        # 7d — signature over the §4 sign input.
        if status != "fail":
            if public_key is not None:
                ok = verify_envelope(envelope, public_key)
                if ok:
                    checks.signature = "pass"
                else:
                    _fail(
                        "bad_signature_i",
                        f"layer {index} signature verification failed",
                        "signature",
                    )
            else:
                checks.signature = "skip"  # no key material (degraded layer)

        results.append(
            LayerResult(
                index=index,
                role=role,
                deployment_id=deployment_id,
                key_id=key_id,
                model=envelope.get("model"),
                requested_model=envelope.get("requested_model"),
                issued_at=issued_at,
                checks=checks,
                status=status,
                error_code=error_code,
                error_message=error_message,
            )
        )

    return results, fatal, degraded, seen_pairs


# --- §6 orchestrator ---------------------------------------------------------

def _invalid(code: str, message: str, **kwargs) -> VerificationResult:
    kwargs.setdefault("layers", [])
    kwargs.setdefault("attribution", None)
    kwargs.setdefault("response_hash", None)
    kwargs.setdefault("depth", 0)
    return VerificationResult(
        status="invalid", severity="red", code=code, message=message, **kwargs
    )


def verify_response(
    request_body: bytes,
    response_body: bytes,
    outermost_envelope,
    registry: "Registry",
    *,
    client_nonce: Optional[str] = None,
    replay_cache: Optional[set] = None,
    now: Optional[datetime] = None,
    response_encoding: Optional[str] = None,
    signs_every_response: bool = False,
    expected_min_depth: Optional[int] = None,
    max_depth: int = MAX_DEPTH,
) -> VerificationResult:
    """Verify a response's signature chain per §6. Returns a VerificationResult.

    Parameters
    ----------
    request_body:
        The client's request body bytes ``B`` (for the ``client_digest`` check).
    response_body:
        The response body ``R`` (raw UTF-8 JSON bytes, as received).
    outermost_envelope:
        The outermost envelope ``E0`` (dict), or None when no signature was
        present (triggers the §16 policy check).
    registry:
        The trust store (deployment → signing-key bindings, §8).
    client_nonce:
        The nonce the client sent; if given, ``E0.nonce`` must equal it.
    replay_cache:
        A mutable set of ``(key_id, nonce)`` pairs; updated on success.
    now:
        Verification instant (default: current UTC time).
    response_encoding:
        ``Content-Encoding`` of ``response_body`` (gzip/deflate/None).
    signs_every_response:
        §16 policy: the endpoint declared it signs every response.
    expected_min_depth:
        §16 strip detection: declared minimum chain depth.
    """
    # §16 — missing-signature policy check.
    if outermost_envelope is None:
        if signs_every_response:
            return _invalid(
                ERR_POLICY_VIOLATION,
                "endpoint declares signs_every_response but the response is unsigned",
            )
        return VerificationResult(
            status="degraded",
            severity="yellow",
            code=None,
            message="response unsigned (endpoint did not declare signs_every_response)",
            depth=0,
            response_hash=None,
            layers=[],
            attribution=None,
        )

    # §6 step 1 — parse + structurally validate E0 (unsupported / unknown_field).
    try:
        validate_envelope(outermost_envelope, require_sig=True)
    except SignatureError as exc:
        return _invalid(exc.code, exc.message)

    # §6 step 2 — expand the chain via parent (depth_exceeded).
    try:
        chain = expand_chain(outermost_envelope, max_depth=max_depth)
    except SignatureError as exc:
        return _invalid(exc.code, exc.message)

    # §16 — strip detection: chain shorter than declared minimum.
    if expected_min_depth is not None and len(chain) < expected_min_depth:
        return _invalid(
            ERR_CHAIN_TRUNCATED,
            f"chain depth {len(chain)} < declared minimum {expected_min_depth}",
            depth=len(chain),
        )

    # Validate every inner envelope structurally.
    for envelope in chain[1:]:
        try:
            validate_envelope(envelope, require_sig=True)
        except SignatureError as exc:
            return _invalid(exc.code, exc.message, depth=len(chain))

    # §6 step 3 — innermost must be the origin.
    if chain[-1].get("role") != ROLE_ORIGIN:
        return _invalid(
            ERR_ORIGIN_MISSING,
            "chain has no origin layer (innermost envelope is not role=origin)",
            depth=len(chain),
        )

    # §6 step 4 — cross-layer consistency (nonce / client_digest / request_hash).
    base = chain[0]
    for envelope in chain[1:]:
        if (
            envelope.get("nonce") != base.get("nonce")
            or envelope.get("client_digest") != base.get("client_digest")
            or envelope.get("request_hash") != base.get("request_hash")
        ):
            return _invalid(
                ERR_CHAIN_MISMATCH,
                "nonce/client_digest/request_hash differ across layers",
                depth=len(chain),
            )

    # §6 step 5 — request binding: client_digest == sha256(B), nonce == client.
    if base.get("client_digest") != sha256_hex(request_body):
        return _invalid(
            ERR_REQUEST_MISMATCH,
            "outermost client_digest != sha256(request_body)",
            depth=len(chain),
        )
    if client_nonce is not None and base.get("nonce") != client_nonce:
        return _invalid(
            ERR_REQUEST_MISMATCH,
            "outermost nonce != client-supplied nonce",
            depth=len(chain),
        )

    # §6 step 6 (v0.7 / §5.2bis) — the client recomputes ONLY the outermost
    # layer's hash, using the mode that layer declares. Inner layers' bytes may
    # be gone (a hop re-serialized the body), so they are anchored by their
    # signed child_hash instead (checked below, step 7f/7g).
    try:
        outer_mode = resolve_hash_mode(chain[0])
    except SignatureError as exc:
        return _invalid(exc.code, exc.message, depth=len(chain))
    computed_hash = response_hash(
        response_body, response_encoding, hash_mode=outer_mode
    )
    # §10bis attribution evidence: per-layer, each layer's own declared mode.
    # A bytes layer matches only if the bytes survived downstream unchanged;
    # a jcs layer matches if the content survived. Mixed chains therefore have
    # mixed matches — that is expected, not an error (see §10bis note).
    matches = [
        envelope.get("response_hash")
        == response_hash(
            response_body,
            response_encoding,
            hash_mode=resolve_hash_mode(envelope),
        )
        for envelope in chain
    ]
    attribution = _attribute(chain, computed_hash, matches)

    # Step 6 seal: the outermost envelope must cover the final body.
    if chain[0].get("response_hash") != computed_hash:
        return _invalid(
            ERR_CHAIN_HASH_MISMATCH,
            "outermost layer's response_hash differs from the final body "
            "(content altered after the last hop emitted it)",
            depth=len(chain),
            response_hash=computed_hash,
            attribution=attribution,
        )

    # §6 step 7f/7g (v0.7 / §5.2bis) — cross-hop content anchoring.
    # 7f: each relay's signed child_hash must equal the inner layer's
    #     response_hash (the hop honestly recorded what it received).
    # 7g: byte-preservation claim. When a relay AND its upstream both declare
    #     hash_mode="bytes", the relay is claiming it forwarded the exact bytes
    #     it received, so response_hash must equal child_hash. A mismatch means
    #     the hop signed different content than it received. 7g is SKIPPED for
    #     jcs (a jcs hop is allowed to re-serialize/transform — e.g. LiteLLM
    #     injects provider_specific_fields — so response_hash != child_hash is
    #     legitimate there; the client trusts the registered hop, §10/§13).
    for index in range(len(chain) - 1):
        outer_env = chain[index]
        inner_env = chain[index + 1]
        child = outer_env.get("child_hash")
        inner_hash = inner_env.get("response_hash")
        if child is None or child != inner_hash:
            return _invalid(
                ERR_CHAIN_HASH_MISMATCH,
                f"layer {index} child_hash does not anchor the inner layer's "
                "response_hash (hop did not record what it received)",
                depth=len(chain),
                response_hash=computed_hash,
                attribution=attribution,
            )
        try:
            both_bytes = (
                resolve_hash_mode(outer_env) == "bytes"
                and resolve_hash_mode(inner_env) == "bytes"
            )
        except SignatureError:
            both_bytes = False
        if both_bytes and outer_env.get("response_hash") != child:
            return _invalid(
                ERR_CHAIN_HASH_MISMATCH,
                f"layer {index} signed different content than it received "
                "(bytes mode claimed, response_hash != child_hash)",
                depth=len(chain),
                response_hash=computed_hash,
                attribution=attribution,
            )

    # §6 step 7 — per-layer key / time / replay / signature.
    layer_results, fatal, degraded, seen_pairs = _verify_layers(
        chain, registry, replay_cache, now
    )

    if fatal is not None:
        return _invalid(
            fatal.code,
            fatal.message,
            depth=len(chain),
            response_hash=computed_hash,
            attribution=attribution,
            layers=layer_results,
        )

    if replay_cache is not None:
        replay_cache.update(seen_pairs)

    if degraded:
        return VerificationResult(
            status="degraded",
            severity="yellow",
            code=ERR_DEPLOYMENT_UNKNOWN,
            message=(
                "chain structurally valid, but a deployment is absent from the "
                "trust store (its signature could not be verified)"
            ),
            depth=len(chain),
            response_hash=computed_hash,
            layers=layer_results,
            attribution=attribution,
        )

    return VerificationResult(
        status="valid",
        severity="green",
        code=None,
        message="signature chain valid",
        depth=len(chain),
        response_hash=computed_hash,
        layers=layer_results,
        attribution=attribution,
    )


# --- §15 display helper ------------------------------------------------------

_SEVERITY_ICON = {"green": "🟢", "yellow": "🟡", "red": "🔴"}
_CHECK_ICON = {"pass": "✅", "warn": "⚠️", "fail": "❌", "skip": "➖"}


def format_verification(result: VerificationResult) -> str:
    """Render a §15-style chain display (one line per layer + attribution)."""
    lines = [
        f"总状态 {_SEVERITY_ICON.get(result.severity, '')} {result.status}"
        + (f"  [{result.code}]" if result.code else ""),
        f"  {result.message}",
        f"  链深 {result.depth}"
        + (f"  H={result.response_hash}" if result.response_hash else ""),
    ]
    for layer in result.layers:
        checks = layer.checks
        lines.append(
            f"  [{layer.index}] {layer.role}  {layer.deployment_id}  "
            f"key={layer.key_id}  model={layer.model}"
            + (f"  requested={layer.requested_model}" if layer.requested_model else "")
        )
        lines.append(
            f"      注册表{_CHECK_ICON.get(checks.registry,'')} "
            f"时间{_CHECK_ICON.get(checks.time,'')} "
            f"重放{_CHECK_ICON.get(checks.replay,'')} "
            f"签名{_CHECK_ICON.get(checks.signature,'')}"
            + (f"  — {layer.error_message}" if layer.error_message else "")
        )
    if result.attribution is not None:
        lines.append(f"  归因（证据）: {result.attribution.evidence}")
    return "\n".join(lines)