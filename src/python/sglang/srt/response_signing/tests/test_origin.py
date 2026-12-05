"""Offline unit tests for the origin signing port layer (``origin.py``).

Covers plan M1 tasks 1.3 (request-binding headers) and 1.6 (mock request/
response, no server): normal signing verifiable by an independent verifier,
body left byte-for-byte untouched, missing/illegal header policy, empty body,
PEM key round-trip, and the optional ``requested_model`` field.
"""

from __future__ import annotations

import pytest

from envelope import decode_header, validate_envelope
from hashing import sha256_hex
from origin import (
    OriginSigningConfig,
    build_origin_envelope,
    derive_key_id,
    resolve_request_binding,
    sign_origin_response,
)
from sealing import response_hash
from signing import (
    Ed25519PrivateKey,
    private_key_to_pem,
    public_key_of,
    verify_envelope,
)

NONCE = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6"
REQUEST_BODY = b'{"model":"qwen3-0.6b","messages":[{"role":"user","content":"hi"}]}'
RESPONSE_BODY = (
    b'{"id":"chatcmpl-1","model":"qwen3-0.6b",'
    b'"choices":[{"message":{"role":"assistant","content":"hello"}}]}'
)
ISSUED_AT = 1764891234


def fixed_key(seed_byte: int = 1) -> Ed25519PrivateKey:
    return Ed25519PrivateKey.from_private_bytes(bytes([seed_byte]) * 32)


@pytest.fixture
def config() -> OriginSigningConfig:
    return OriginSigningConfig(
        private_key=fixed_key(1),
        key_id="origin-key-01",
        deployment_id="origin-a100",
        model="qwen3-0.6b",
    )


def make_binding(config, *, nonce=NONCE, digest=None, request_body=REQUEST_BODY):
    if digest is None:
        digest = sha256_hex(request_body)
    return resolve_request_binding(
        nonce_header=nonce,
        digest_header=digest,
        request_body=request_body,
        config=config,
    )


# --- normal signing -----------------------------------------------------------

def test_sign_produces_independently_verifiable_origin_header(config):
    binding = make_binding(config)
    header = sign_origin_response(
        binding=binding,
        response_body=RESPONSE_BODY,
        config=config,
        issued_at=ISSUED_AT,
    )

    # An independent verifier decodes the header and checks everything.
    envelope = decode_header(header)
    validate_envelope(envelope, require_sig=True)  # structural validation
    assert verify_envelope(envelope, public_key_of(config.private_key))

    assert envelope["role"] == "origin"
    assert envelope["v"] == 1
    assert envelope["alg"] == "ed25519"
    assert envelope["key_id"] == "origin-key-01"
    assert envelope["deployment_id"] == "origin-a100"
    assert envelope["nonce"] == NONCE
    assert envelope["client_digest"] == sha256_hex(REQUEST_BODY)
    assert envelope["request_hash"] == sha256_hex(REQUEST_BODY)
    assert envelope["response_hash"] == response_hash(RESPONSE_BODY)
    assert envelope["issued_at"] == ISSUED_AT


def test_origin_envelope_omits_parent_and_child_hash(config):
    binding = make_binding(config)
    envelope = build_origin_envelope(
        binding=binding,
        response_body=RESPONSE_BODY,
        config=config,
        issued_at=ISSUED_AT,
    )
    # Origin must NOT carry parent / child_hash (§4); they are relay-only.
    assert "parent" not in envelope
    assert "child_hash" not in envelope
    # requested_model omitted when absent (present-but-null fails validation).
    assert "requested_model" not in envelope


def test_response_body_is_not_modified(config):
    # ADR-008: the origin signs via a header and never touches the body. The
    # function returns only a header string; the caller's body bytes are intact.
    binding = make_binding(config)
    before = bytearray(RESPONSE_BODY)
    sign_origin_response(
        binding=binding,
        response_body=RESPONSE_BODY,
        config=config,
        issued_at=ISSUED_AT,
    )
    assert bytearray(RESPONSE_BODY) == before


# --- missing-header policy (task 1.3) -----------------------------------------

def test_missing_nonce_rejects_by_default(config):
    with pytest.raises(ValueError):
        resolve_request_binding(
            nonce_header=None,
            digest_header=sha256_hex(REQUEST_BODY),
            request_body=REQUEST_BODY,
            config=config,  # generate_nonce_if_missing defaults to False
        )


def test_missing_nonce_generates_when_enabled():
    config = OriginSigningConfig(
        private_key=fixed_key(1),
        key_id="k",
        deployment_id="d",
        model="m",
        generate_nonce_if_missing=True,
    )
    binding = resolve_request_binding(
        nonce_header=None,
        digest_header=sha256_hex(REQUEST_BODY),
        request_body=REQUEST_BODY,
        config=config,
    )
    assert len(binding.nonce) == 32
    int(binding.nonce, 16)  # valid hex


def test_missing_digest_derives_from_request_hash(config):
    # derive_digest_if_missing defaults to True: client_digest := request_hash.
    binding = resolve_request_binding(
        nonce_header=NONCE,
        digest_header=None,
        request_body=REQUEST_BODY,
        config=config,
    )
    assert binding.client_digest == binding.request_hash


def test_missing_digest_rejects_when_derivation_disabled():
    config = OriginSigningConfig(
        private_key=fixed_key(1),
        key_id="k",
        deployment_id="d",
        model="m",
        derive_digest_if_missing=False,
    )
    with pytest.raises(ValueError):
        resolve_request_binding(
            nonce_header=NONCE,
            digest_header=None,
            request_body=REQUEST_BODY,
            config=config,
        )


# --- illegal header values (task 1.3) -----------------------------------------

@pytest.mark.parametrize("bad_nonce", ["XYZ", "a" * 31, "a" * 33, "A" * 32, "g" * 32])
def test_malformed_nonce_rejected(config, bad_nonce):
    with pytest.raises(ValueError):
        resolve_request_binding(
            nonce_header=bad_nonce,
            digest_header=sha256_hex(REQUEST_BODY),
            request_body=REQUEST_BODY,
            config=config,
        )


@pytest.mark.parametrize("bad_digest", ["not-a-hash", "sha256:zz", "00", ""])
def test_malformed_digest_rejected(config, bad_digest):
    if bad_digest == "":
        pytest.skip("empty digest is treated as missing, covered above")
    with pytest.raises(ValueError):
        resolve_request_binding(
            nonce_header=NONCE,
            digest_header=bad_digest,
            request_body=REQUEST_BODY,
            config=config,
        )


def test_digest_bare_hex_normalized(config):
    bare = sha256_hex(REQUEST_BODY).split(":", 1)[1]  # 64 hex, no prefix
    binding = resolve_request_binding(
        nonce_header=NONCE,
        digest_header=bare,
        request_body=REQUEST_BODY,
        config=config,
    )
    assert binding.client_digest == "sha256:" + bare


# --- edge cases (task 1.6 coverage) -------------------------------------------

def test_empty_response_body(config):
    binding = make_binding(config)
    header = sign_origin_response(
        binding=binding,
        response_body=b"",
        config=config,
        issued_at=ISSUED_AT,
    )
    envelope = decode_header(header)
    assert verify_envelope(envelope, public_key_of(config.private_key))
    assert envelope["response_hash"] == response_hash(b"")


def test_requested_model_included_when_provided(config):
    binding = make_binding(config)
    envelope = build_origin_envelope(
        binding=binding,
        response_body=RESPONSE_BODY,
        config=config,
        issued_at=ISSUED_AT,
        requested_model="qwen3-32b",
    )
    assert envelope["requested_model"] == "qwen3-32b"
    # Still structurally valid.
    validate_envelope({**envelope, "sig": "x" * 8}, require_sig=True)


# --- key loading (task 1.6: missing key) --------------------------------------

def test_from_pem_roundtrip():
    key = fixed_key(5)
    pem = private_key_to_pem(key)
    config = OriginSigningConfig.from_pem(
        key_pem=pem, key_id="k", deployment_id="d", model="m"
    )
    binding = make_binding(config)
    header = sign_origin_response(
        binding=binding,
        response_body=RESPONSE_BODY,
        config=config,
        issued_at=ISSUED_AT,
    )
    envelope = decode_header(header)
    # Round-tripped key yields the same public key => signature verifies.
    assert verify_envelope(envelope, public_key_of(key))


def test_from_pem_rejects_garbage():
    with pytest.raises((ValueError, TypeError)):
        OriginSigningConfig.from_pem(
            key_pem=b"-----BEGIN NOT A KEY-----\nAAAA\n-----END NOT A KEY-----\n",
            key_id="k",
            deployment_id="d",
            model="m",
        )


# --- full integration flow (what serving_chat.py will do) ---------------------

def test_full_integration_flow_resolve_sign_verify(config):
    # Simulate an incoming request carrying the binding headers.
    request_headers = {
        "X-LLM-Nonce": NONCE,
        "X-LLM-Request-Digest": sha256_hex(REQUEST_BODY),
    }
    binding = resolve_request_binding(
        nonce_header=request_headers["X-LLM-Nonce"],
        digest_header=request_headers["X-LLM-Request-Digest"],
        request_body=REQUEST_BODY,
        config=config,
    )
    header = sign_origin_response(
        binding=binding,
        response_body=RESPONSE_BODY,
        config=config,
        issued_at=ISSUED_AT,
    )

    # Independent client-side verification of the full origin signature.
    envelope = decode_header(header)
    validate_envelope(envelope, require_sig=True)
    assert verify_envelope(envelope, public_key_of(config.private_key))
    assert envelope["response_hash"] == response_hash(RESPONSE_BODY)
    assert envelope["nonce"] == NONCE
    assert envelope["client_digest"] == sha256_hex(REQUEST_BODY)


def test_derive_key_id_is_stable_and_deterministic():
    pem = private_key_to_pem(fixed_key(7))
    kid = derive_key_id(pem)
    # 16 lowercase hex chars, derived from sha256(SPKI(public_key)).
    assert len(kid) == 16
    assert all(c in "0123456789abcdef" for c in kid)
    # Stable across calls and across str/bytes encodings of the same PEM.
    assert derive_key_id(pem) == kid
    assert derive_key_id(pem.decode("ascii")) == kid
    # Distinct keys yield distinct key ids.
    assert derive_key_id(private_key_to_pem(fixed_key(8))) != kid