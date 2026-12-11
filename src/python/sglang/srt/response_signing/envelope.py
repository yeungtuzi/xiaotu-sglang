"""Envelope schema, field whitelist (§4), sign-input construction, structural
validation, and wire encoding/decoding.

The envelope is the signed unit. Its sign input (§4) is the canonical JSON of a
closed whitelist of fields (``sig`` excluded); unknown top-level fields are
rejected (P2). ``parent`` is a *canonicalized string* (not a nested object),
carrying the upstream envelope opaquely (§4 / §6).

This module is pure (no crypto): signing / verification live in ``signing.py``.
"""

from __future__ import annotations

import re

try:  # in-package import
    from .canonical import canonicalize_bytes
    from .errors import (
        ERR_CHILD_HASH_MISSING,
        ERR_INVALID_ENVELOPE,
        ERR_ORIGIN_MISSING,
        ERR_UNKNOWN_FIELD,
        ERR_UNSUPPORTED,
        SignatureError,
    )
    from .hashing import is_hash_string
    from .wire import b64url_decode, b64url_encode, parse_json_strict
except ImportError:  # standalone (tests put the module dir on sys.path)
    from canonical import canonicalize_bytes
    from errors import (
        ERR_CHILD_HASH_MISSING,
        ERR_INVALID_ENVELOPE,
        ERR_ORIGIN_MISSING,
        ERR_UNKNOWN_FIELD,
        ERR_UNSUPPORTED,
        SignatureError,
    )
    from hashing import is_hash_string
    from wire import b64url_decode, b64url_encode, parse_json_strict

PROTOCOL_VERSION = 1
MAX_DEPTH = 8  # §2.4 / §6 step 2 (configurable)

ROLE_ORIGIN = "origin"
ROLE_RELAY = "relay"

# Algorithms this build signs/verifies with (P1: the algorithm is fixed by
# v/alg, never inferred from sig bytes). ES256 is a documented extension point
# (ADR-018): add it here and register a handler in signing.py.
SUPPORTED_ALGS = frozenset({"ed25519"})

# §5.2 (v0.7 / ADR-020): how this layer computed ``response_hash``.
#   bytes = sha256 over the raw body bytes with only top-level llm_signature
#           stripped (v0.6/G22; strongest, requires byte-preserving hops).
#   jcs   = sha256 over the JCS canonicalization of the parsed body with
#           top-level llm_signature removed (content anchor; survives gateways
#           that deserialize/serialize the body, e.g. LiteLLM 1.112.2).
# Missing ``hash_mode`` means ``bytes`` (backward compatible with v0.6).
HASH_MODE_BYTES = "bytes"
HASH_MODE_JCS = "jcs"
HASH_MODES = frozenset({HASH_MODE_BYTES, HASH_MODE_JCS})
DEFAULT_HASH_MODE = HASH_MODE_BYTES

# §4 sign-input whitelist, in a stable order (canonicalization re-sorts anyway).
# ``sig`` is deliberately absent — it is not part of the signed input.
_SIGN_INPUT_FIELDS = (
    "v",
    "alg",
    "key_id",
    "role",
    "deployment_id",
    "model",
    "requested_model",  # optional; relay only
    "client_digest",
    "request_hash",
    "nonce",
    "response_hash",
    "issued_at",
    "hash_mode",  # optional; defaults to bytes (§5.2 v0.7)
    "child_hash",  # relay required; origin omits
    "parent",  # relay only; canonicalized string
)

# Fields that must be present on every envelope.
_REQUIRED_FIELDS = (
    "v",
    "alg",
    "key_id",
    "role",
    "deployment_id",
    "model",
    "client_digest",
    "request_hash",
    "nonce",
    "response_hash",
    "issued_at",
)

# Every field allowed at the top level of an envelope (whitelist closed, P2).
_ENVELOPE_FIELDS = frozenset(_SIGN_INPUT_FIELDS) | {"sig"}

_NONCE_RE = re.compile(r"^[0-9a-f]{32}$")


def build_sign_input(envelope: dict) -> dict:
    """Extract the §4 sign-input fields from ``envelope`` (``sig`` excluded)."""
    if not isinstance(envelope, dict):
        raise SignatureError(ERR_INVALID_ENVELOPE, "envelope must be a JSON object")
    return {name: envelope[name] for name in _SIGN_INPUT_FIELDS if name in envelope}


def resolve_hash_mode(envelope: dict) -> str:
    """§5.2 (v0.7): the hash mode a layer declares, defaulting to ``bytes``.

    Callers that need to recompute ``response_hash`` must use this, never
    assume ``bytes`` — a relay that re-serialized the body declares ``jcs``.
    """
    mode = envelope.get("hash_mode", DEFAULT_HASH_MODE)
    if mode not in HASH_MODES:
        raise SignatureError(
            ERR_UNSUPPORTED, f"unsupported hash_mode: {mode!r}", hash_mode=mode
        )
    return mode


def envelope_sign_input_bytes(envelope: dict) -> bytes:
    """Canonical UTF-8 bytes of the §4 sign input (what a signature covers)."""
    return canonicalize_bytes(build_sign_input(envelope))


def canonical_envelope_bytes(envelope: dict) -> bytes:
    """Canonical UTF-8 bytes of the whole envelope (header / body value / parent)."""
    return canonicalize_bytes(envelope)


def validate_envelope(envelope, *, require_sig: bool = False) -> dict:
    """Structurally validate a single envelope against §4 / §2.4.

    Raises ``SignatureError`` with the matching §9 code. Does not walk the
    parent chain (depth / chain / hash checks live in ``verify.py``).
    """
    if not isinstance(envelope, dict):
        raise SignatureError(ERR_INVALID_ENVELOPE, "envelope must be a JSON object")

    # P2: closed whitelist — an unknown top-level field is a hard reject.
    for key in envelope:
        if key not in _ENVELOPE_FIELDS:
            raise SignatureError(
                ERR_UNKNOWN_FIELD, f"unknown top-level field: {key!r}", field=key
            )

    # Required fields present.
    for name in _REQUIRED_FIELDS:
        if name not in envelope:
            raise SignatureError(
                ERR_INVALID_ENVELOPE, f"missing required field: {name}", field=name
            )

    # v: an unknown version must reject, with no fallback (P10).
    v = envelope["v"]
    if not isinstance(v, int) or isinstance(v, bool) or v != PROTOCOL_VERSION:
        raise SignatureError(
            ERR_UNSUPPORTED, f"unsupported protocol version: {v!r}", v=v
        )

    # alg: must be in the whitelist (P1).
    alg = envelope["alg"]
    if alg not in SUPPORTED_ALGS:
        raise SignatureError(ERR_UNSUPPORTED, f"unsupported alg: {alg!r}", alg=alg)

    # role.
    role = envelope["role"]
    if role not in (ROLE_ORIGIN, ROLE_RELAY):
        raise SignatureError(
            ERR_INVALID_ENVELOPE, f"invalid role: {role!r}", role=role
        )

    # Identifying strings.
    for name in ("key_id", "deployment_id", "model"):
        value = envelope[name]
        if not isinstance(value, str) or not value:
            raise SignatureError(
                ERR_INVALID_ENVELOPE, f"{name} must be a non-empty string", field=name
            )

    # nonce: 32 lowercase hex (§5.1).
    if not isinstance(envelope["nonce"], str) or not _NONCE_RE.match(
        envelope["nonce"]
    ):
        raise SignatureError(
            ERR_INVALID_ENVELOPE,
            "nonce must be 32 lowercase hex characters",
            field="nonce",
        )

    # Hash fields use the sha256:<64 hex> wire format (§5).
    for name in ("client_digest", "request_hash", "response_hash"):
        if not is_hash_string(envelope[name]):
            raise SignatureError(
                ERR_INVALID_ENVELOPE, f"{name} must be 'sha256:<64 hex>'", field=name
            )

    # issued_at: positive integer seconds (§3).
    issued = envelope["issued_at"]
    if not isinstance(issued, int) or isinstance(issued, bool) or issued <= 0:
        raise SignatureError(
            ERR_INVALID_ENVELOPE,
            "issued_at must be a positive integer",
            field="issued_at",
        )

    # requested_model: optional, non-empty string when present.
    if "requested_model" in envelope:
        requested = envelope["requested_model"]
        if not isinstance(requested, str) or not requested:
            raise SignatureError(
                ERR_INVALID_ENVELOPE,
                "requested_model must be a non-empty string",
                field="requested_model",
            )

    # hash_mode (§5.2 v0.7): optional; missing means bytes. An invalid value
    # is a hard reject (unsupported) — never silently coerced.
    if "hash_mode" in envelope:
        mode = envelope["hash_mode"]
        if mode not in HASH_MODES:
            raise SignatureError(
                ERR_UNSUPPORTED,
                f"unsupported hash_mode: {mode!r}",
                hash_mode=mode,
            )

    # Role-specific rules (§2.4 / §4 / §6).
    if role == ROLE_ORIGIN:
        if "parent" in envelope:
            raise SignatureError(
                ERR_ORIGIN_MISSING,
                "origin envelope must not carry parent",
                field="parent",
            )
        if "child_hash" in envelope:
            raise SignatureError(
                ERR_INVALID_ENVELOPE,
                "origin envelope must not carry child_hash",
                field="child_hash",
            )
    else:  # relay
        if "parent" not in envelope:
            raise SignatureError(
                ERR_INVALID_ENVELOPE, "relay envelope missing parent", field="parent"
            )
        if not isinstance(envelope["parent"], str):
            raise SignatureError(
                ERR_INVALID_ENVELOPE,
                "parent must be a canonicalized string (not a nested object)",
                field="parent",
            )
        if "child_hash" not in envelope:
            raise SignatureError(
                ERR_CHILD_HASH_MISSING, "relay envelope missing child_hash"
            )
        if not is_hash_string(envelope["child_hash"]):
            raise SignatureError(
                ERR_INVALID_ENVELOPE,
                "child_hash must be 'sha256:<64 hex>'",
                field="child_hash",
            )

    # sig: when required (verification) it must be present and a base64url string.
    if require_sig and "sig" not in envelope:
        raise SignatureError(
            ERR_INVALID_ENVELOPE, "envelope missing sig", field="sig"
        )
    if "sig" in envelope and not isinstance(envelope["sig"], str):
        raise SignatureError(
            ERR_INVALID_ENVELOPE, "sig must be a base64url string", field="sig"
        )

    return envelope


def encode_header(envelope: dict) -> str:
    """Encode an envelope for the ``X-LLM-Signature`` header (§2.2).

    Canonical JSON → UTF-8 → base64url without padding.
    """
    return b64url_encode(canonical_envelope_bytes(envelope))


def decode_header(header_value: str) -> dict:
    """Decode an ``X-LLM-Signature`` header value into an envelope dict."""
    if not isinstance(header_value, str):
        raise SignatureError(ERR_INVALID_ENVELOPE, "header value must be a string")
    try:
        raw = b64url_decode(header_value)
    except ValueError as exc:
        raise SignatureError(
            ERR_INVALID_ENVELOPE, f"invalid header base64url: {exc}"
        ) from exc
    try:
        envelope = parse_json_strict(raw)
    except ValueError as exc:
        raise SignatureError(
            ERR_INVALID_ENVELOPE, f"header is not valid JSON: {exc}"
        ) from exc
    if not isinstance(envelope, dict):
        raise SignatureError(
            ERR_INVALID_ENVELOPE, "header envelope must be a JSON object"
        )
    return envelope


def parse_parent(parent: str) -> dict:
    """Parse a ``parent`` canonicalized string into the upstream envelope dict."""
    if not isinstance(parent, str):
        raise SignatureError(
            ERR_INVALID_ENVELOPE, "parent must be a canonicalized string"
        )
    try:
        upstream = parse_json_strict(parent.encode("utf-8"))
    except ValueError as exc:
        raise SignatureError(
            ERR_INVALID_ENVELOPE, f"parent is not valid canonical JSON: {exc}"
        ) from exc
    if not isinstance(upstream, dict):
        raise SignatureError(
            ERR_INVALID_ENVELOPE, "parent must decode to a JSON object"
        )
    return upstream