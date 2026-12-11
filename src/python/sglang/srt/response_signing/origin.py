"""Origin-side response signing (port layer).

The inference engine acting as the chain **origin** signs every response and
delivers the signature exclusively through the ``X-LLM-Signature`` response
HEADER — the response body is never modified (ADR-008). Downstream relays read
that header, verify it, re-sign, and append their own envelope to the body.

This module is deliberately pure (stdlib + ``cryptography`` only, no sglang /
torch imports) so that it is offline-unit-testable and can be wired into
``serving_chat.py`` behind a minimal patch.

Flow (per request):

1. :func:`resolve_request_binding` reads the client's request-binding headers
   (``X-LLM-Nonce``, ``X-LLM-Request-Digest``), applies the missing-header
   policy, and computes ``request_hash`` over the bytes the origin received.
2. :func:`sign_origin_response` assembles the origin envelope (§4), signs it,
   and returns the ``X-LLM-Signature`` header value.

The caller is responsible for setting the returned string as a response header
and for never rewriting the response body.
"""

from __future__ import annotations

import re
import secrets
import time
from dataclasses import dataclass

try:  # in-package import
    from .envelope import encode_header
    from .hashing import is_hash_string, sha256_hex
    from .sealing import response_hash
    from .signing import (
        Ed25519PrivateKey,
        load_private_key_from_pem,
        public_key_of,
        sign_envelope,
        spki_sha256_hex,
    )
except ImportError:  # standalone (tests put the module dir on sys.path)
    from envelope import encode_header
    from hashing import is_hash_string, sha256_hex
    from sealing import response_hash
    from signing import (
        Ed25519PrivateKey,
        load_private_key_from_pem,
        public_key_of,
        sign_envelope,
        spki_sha256_hex,
    )

__all__ = [
    "NONCE_HEADER",
    "REQUEST_DIGEST_HEADER",
    "SIGNATURE_HEADER",
    "RequestBinding",
    "OriginSigningConfig",
    "derive_key_id",
    "resolve_request_binding",
    "build_origin_envelope",
    "sign_origin_response",
    "sign_origin_response_envelope",
]

# Wire header names (§2.2 origin signature; §5 request binding).
NONCE_HEADER = "X-LLM-Nonce"
REQUEST_DIGEST_HEADER = "X-LLM-Request-Digest"
SIGNATURE_HEADER = "X-LLM-Signature"

_NONCE_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class RequestBinding:
    """Request-bound values the origin echoes into the origin envelope (§5).

    * ``nonce`` — 32 lowercase hex; echoed from ``X-LLM-Nonce`` (or minted by
      the origin when the generate-on-missing policy is enabled).
    * ``client_digest`` — ``sha256:<hex>``; echoed from ``X-LLM-Request-Digest``
      (the origin does NOT recompute it — §5).
    * ``request_hash`` — ``sha256:<hex>`` over the request bytes the origin
      actually received.
    """

    nonce: str
    client_digest: str
    request_hash: str


@dataclass(frozen=True)
class OriginSigningConfig:
    """Static configuration for origin signing (from the ``--signing-*`` flags)."""

    private_key: Ed25519PrivateKey
    key_id: str
    deployment_id: str
    model: str
    alg: str = "ed25519"
    # §5.2 (v0.7 / ADR-020): how response_hash is computed.
    #   "bytes" (default) = v0.6 byte seal; strongest, needs byte-preserving
    #                      downstream hops (direct connection).
    #   "jcs" = RFC 8785 content anchor; required when the response will pass
    #           through a gateway that re-serializes the body (LiteLLM et al).
    hash_mode: str = "bytes"
    # Missing-header policy (plan M1 task 1.3):
    #   generate_nonce_if_missing: False => reject; True => origin mints a nonce.
    #   derive_digest_if_missing:  True  => client_digest := request_hash.
    generate_nonce_if_missing: bool = False
    derive_digest_if_missing: bool = True

    @classmethod
    def from_pem(
        cls,
        *,
        key_pem,
        key_id: str,
        deployment_id: str,
        model: str,
        alg: str = "ed25519",
        **policy,
    ) -> "OriginSigningConfig":
        """Build a config from a PKCS#8 PEM private key (bytes or str)."""
        if isinstance(key_pem, str):
            key_pem = key_pem.encode("ascii")
        private_key = load_private_key_from_pem(key_pem)
        return cls(
            private_key=private_key,
            key_id=key_id,
            deployment_id=deployment_id,
            model=model,
            alg=alg,
            **policy,
        )


def derive_key_id(key_pem) -> str:
    """Derive a stable ``key_id`` from a PKCS#8 PEM private key.

    The plan's startup flags (``--signing-key`` etc.) do not carry an explicit
    key id, so we derive one deterministically from the key material: the first
    16 hex chars of ``sha256(SPKI(public_key))``. It is stable across restarts
    and a verifier building the registry (§8) from the same public key can
    reproduce it.
    """
    if isinstance(key_pem, str):
        key_pem = key_pem.encode("ascii")
    public_key = public_key_of(load_private_key_from_pem(key_pem))
    return spki_sha256_hex(public_key)[:16]


def _normalize_digest(value: str) -> str:
    """Accept ``sha256:<hex>`` or bare 64-hex; return the canonical hash string."""
    if is_hash_string(value):
        return value
    if _HEX64_RE.match(value):
        return "sha256:" + value
    raise ValueError("request digest must be 'sha256:<64 hex>' or bare 64-hex")


def resolve_request_binding(
    *,
    nonce_header,
    digest_header,
    request_body: bytes,
    config: OriginSigningConfig,
) -> RequestBinding:
    """Resolve request-bound values, applying the missing-header policy.

    Raises ``ValueError`` on malformed header values (callers map this to HTTP
    400) or when a required header is missing under the reject policy.
    """
    # --- nonce -------------------------------------------------------------
    if nonce_header is None or nonce_header == "":
        if not config.generate_nonce_if_missing:
            raise ValueError(
                "missing X-LLM-Nonce header and origin nonce generation is disabled"
            )
        nonce = secrets.token_hex(16)  # 32 lowercase hex
    else:
        nonce = nonce_header
        if not _NONCE_RE.match(nonce):
            raise ValueError("X-LLM-Nonce must be exactly 32 lowercase hex characters")

    # --- request_hash (origin-computed over received bytes) ----------------
    request_hash = sha256_hex(request_body)

    # --- client_digest (echo of the client's digest; never recomputed) -----
    if digest_header is None or digest_header == "":
        if not config.derive_digest_if_missing:
            raise ValueError(
                "missing X-LLM-Request-Digest header and derivation is disabled"
            )
        client_digest = request_hash
    else:
        client_digest = _normalize_digest(digest_header)

    return RequestBinding(
        nonce=nonce, client_digest=client_digest, request_hash=request_hash
    )


def build_origin_envelope(
    *,
    binding: RequestBinding,
    response_body: bytes,
    config: OriginSigningConfig,
    issued_at: int,
    response_encoding=None,
    requested_model=None,
) -> dict:
    """Assemble the unsigned origin envelope per §4 (no ``sig``, no ``parent``)."""
    envelope = {
        "v": 1,
        "alg": config.alg,
        "key_id": config.key_id,
        "role": "origin",
        "deployment_id": config.deployment_id,
        "model": config.model,
        "client_digest": binding.client_digest,
        "request_hash": binding.request_hash,
        "nonce": binding.nonce,
        "response_hash": response_hash(
            response_body, response_encoding, hash_mode=config.hash_mode
        ),
        "issued_at": issued_at,
    }
    # requested_model is OPTIONAL: omit the field entirely when absent (a
    # present-but-null value fails structural validation).
    if requested_model is not None:
        envelope["requested_model"] = requested_model
    # hash_mode is OPTIONAL (§5.2 v0.7): omit when "bytes" so v0.6 envelopes
    # stay byte-identical; emit it explicitly only for non-default modes.
    if config.hash_mode != "bytes":
        envelope["hash_mode"] = config.hash_mode
    return envelope


def _build_signed_origin_envelope(
    *,
    binding: RequestBinding,
    response_body: bytes,
    config: OriginSigningConfig,
    issued_at,
    response_encoding=None,
    requested_model=None,
) -> dict:
    """Build the origin envelope over ``response_body`` and attach ``sig``.

    Shared by the header channel (:func:`sign_origin_response`) and the
    body-envelope channel (:func:`sign_origin_response_envelope`). ``response_body``
    is the wire body the origin is about to emit; ``response_hash`` covers it with
    the top-level ``llm_signature`` stripped (so a body that already carries an
    ``llm_signature`` member hashes the same as one without — §5.2).
    """
    envelope = build_origin_envelope(
        binding=binding,
        response_body=response_body,
        config=config,
        issued_at=issued_at,
        response_encoding=response_encoding,
        requested_model=requested_model,
    )
    envelope["sig"] = sign_envelope(envelope, config.private_key)
    return envelope


def sign_origin_response(
    *,
    binding: RequestBinding,
    response_body: bytes,
    config: OriginSigningConfig,
    issued_at=None,
    response_encoding=None,
    requested_model=None,
) -> str:
    """Return the ``X-LLM-Signature`` header value for this response.

    The response body is never modified; the caller sets the returned string as
    a response header only (ADR-008). ``issued_at`` defaults to the current UTC
    epoch second (injectable for deterministic tests).
    """
    if issued_at is None:
        issued_at = int(time.time())
    envelope = _build_signed_origin_envelope(
        binding=binding,
        response_body=response_body,
        config=config,
        issued_at=issued_at,
        response_encoding=response_encoding,
        requested_model=requested_model,
    )
    return encode_header(envelope)


def sign_origin_response_envelope(
    *,
    binding: RequestBinding,
    response_body: bytes,
    config: OriginSigningConfig,
    issued_at=None,
    response_encoding=None,
    requested_model=None,
) -> dict:
    """Return the SIGNED origin envelope as a dict (for the body channel).

    v0.7 / ADR-020: gateways such as LiteLLM drop upstream ``X-LLM-Signature``
    headers, so the only channel that survives a relay is the response body's
    top-level ``llm_signature`` member. This returns the signed envelope dict;
    the caller embeds it with
    :func:`sealing.set_top_level_member(body, "llm_signature", <canonical>)`.

    When the origin will be relayed, ``config.hash_mode`` should be ``"jcs"``:
    a re-serializing gateway changes the bytes but not the content, so only the
    content anchor stays verifiable downstream (§5.2bis).
    """
    if issued_at is None:
        issued_at = int(time.time())
    return _build_signed_origin_envelope(
        binding=binding,
        response_body=response_body,
        config=config,
        issued_at=issued_at,
        response_encoding=response_encoding,
        requested_model=requested_model,
    )