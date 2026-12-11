"""v0.7 / ADR-020 ``hash_mode`` dual-mode tests.

Covers the M1.8-driven protocol change: ``bytes`` (v0.6 byte seal, default) vs
``jcs`` (RFC 8785 content anchor). Key properties proven here:

1. ``jcs`` is a CONTENT anchor — it survives a gateway re-serialization that
   only reorders top-level keys (bytes seal does not).
2. ``jcs`` still detects real content tampering.
3. ``hash_mode`` is inside the §4 sign-input, so flipping it breaks the sig.
4. A mixed chain (origin ``bytes`` + relay ``jcs``) verifies when honest.
5. A ``jcs`` relay that re-serializes AND injects ``provider_specific_fields``
   (the measured LiteLLM 1.112.2 rewrite) still verifies — the relay re-signs
   the transformed content and anchors the origin via ``child_hash``.
6. An invalid ``hash_mode`` value is a hard ``unsupported`` reject.
7. Backward compatibility: an envelope with no ``hash_mode`` behaves as ``bytes``.
"""

from datetime import datetime, timezone

import pytest

import chain_builder as cb
from envelope import canonical_envelope_bytes, resolve_hash_mode, validate_envelope
from errors import ERR_BAD_SIGNATURE, ERR_CHAIN_HASH_MISMATCH, ERR_UNSUPPORTED
from origin import (
    OriginSigningConfig,
    resolve_request_binding,
    sign_origin_response,
    sign_origin_response_envelope,
)
from sealing import response_hash, set_top_level_member
from signing import sign_envelope
from verify import verify_response

from test_verify import (  # reuse the established fixtures
    MODEL,
    NONCE,
    NOW,
    ORIGIN_DEP,
    ORIGIN_KEY,
    ORIGIN_KEY_ID,
    RELAY0_DEP,
    RELAY0_KEY,
    RELAY0_KEY_ID,
    RELAY1_DEP,
    RELAY1_KEY,
    RELAY1_KEY_ID,
    REQUEST_BODY,
    RESPONSE_BODY,
)
from registry import DeploymentRecord, Registry


def _registry_for(origin_dep, origin_key, origin_kid, relays):
    reg = Registry()
    reg.add_deployment(
        DeploymentRecord(
            deployment_id=origin_dep,
            role="origin",
            model=MODEL,
            signing_keys=[cb.key_record(origin_kid, origin_key)],
            signs_every_response=True,
        )
    )
    for dep, key, kid in relays:
        reg.add_deployment(
            DeploymentRecord(
                deployment_id=dep,
                role="relay",
                model=MODEL,
                signing_keys=[cb.key_record(kid, key)],
                signs_every_response=True,
            )
        )
    return reg


# --- 1. jcs is a content anchor; bytes is not --------------------------------

def test_jcs_survives_key_reorder_bytes_does_not():
    body_a = b'{"id":"x","object":"chat.completion","model":"m"}'
    body_b = b'{"model":"m","object":"chat.completion","id":"x"}'
    assert body_a != body_b  # different bytes, same content
    # jcs: content anchor → identical hash despite reordering.
    assert response_hash(body_a, hash_mode="jcs") == response_hash(
        body_b, hash_mode="jcs"
    )
    # bytes: byte seal → different hash (this is the v0.6 behavior).
    assert response_hash(body_a, hash_mode="bytes") != response_hash(
        body_b, hash_mode="bytes"
    )


def test_jcs_detects_content_change():
    body_a = b'{"id":"x","content":"Hello!"}'
    body_b = b'{"id":"x","content":"Hola!"}'
    assert response_hash(body_a, hash_mode="jcs") != response_hash(
        body_b, hash_mode="jcs"
    )


# --- 2. hash_mode is signed ---------------------------------------------------

def test_hash_mode_is_part_of_sign_input():
    """Flipping hash_mode after signing must break signature verification."""
    from signing import verify_envelope

    env = cb.build_origin_envelope(
        private_key=ORIGIN_KEY,
        key_id=ORIGIN_KEY_ID,
        deployment_id=ORIGIN_DEP,
        model=MODEL,
        client_digest=cb.sha256_hex(REQUEST_BODY),
        request_hash=cb.sha256_hex(REQUEST_BODY),
        nonce=NONCE,
        response_body=RESPONSE_BODY,
        issued_at=cb.DEFAULT_ISSUED_AT,
        hash_mode="jcs",
    )
    assert env["hash_mode"] == "jcs"
    pub = cb.public_key_of(ORIGIN_KEY)
    assert verify_envelope(env, pub) is True
    # Tamper: flip the declared mode without re-signing.
    env["hash_mode"] = "bytes"
    assert verify_envelope(env, pub) is False


def test_invalid_hash_mode_is_unsupported():
    env = cb.build_origin_envelope(
        private_key=ORIGIN_KEY,
        key_id=ORIGIN_KEY_ID,
        deployment_id=ORIGIN_DEP,
        model=MODEL,
        client_digest=cb.sha256_hex(REQUEST_BODY),
        request_hash=cb.sha256_hex(REQUEST_BODY),
        nonce=NONCE,
        response_body=RESPONSE_BODY,
        issued_at=cb.DEFAULT_ISSUED_AT,
        hash_mode="jcs",
    )
    env["hash_mode"] = "sha3"  # not a declared mode
    with pytest.raises(Exception) as excinfo:
        validate_envelope(env, require_sig=True)
    assert excinfo.value.code == ERR_UNSUPPORTED


def test_missing_hash_mode_defaults_to_bytes():
    env = cb.build_origin_envelope(
        private_key=ORIGIN_KEY,
        key_id=ORIGIN_KEY_ID,
        deployment_id=ORIGIN_DEP,
        model=MODEL,
        client_digest=cb.sha256_hex(REQUEST_BODY),
        request_hash=cb.sha256_hex(REQUEST_BODY),
        nonce=NONCE,
        response_body=RESPONSE_BODY,
        issued_at=cb.DEFAULT_ISSUED_AT,
        hash_mode="bytes",
    )
    assert "hash_mode" not in env  # omitted for the default mode
    assert resolve_hash_mode(env) == "bytes"


# --- 3. jcs origin + re-serializing jcs relay verifies -----------------------

def test_jcs_chain_survives_reordering_relay():
    """Origin signs jcs; a relay re-serializes (key reorder only) and re-signs
    jcs. Content is unchanged, so the chain verifies green."""
    client_digest = cb.sha256_hex(REQUEST_BODY)
    request_hash = cb.sha256_hex(REQUEST_BODY)

    origin_env = cb.build_origin_envelope(
        private_key=ORIGIN_KEY,
        key_id=ORIGIN_KEY_ID,
        deployment_id=ORIGIN_DEP,
        model=MODEL,
        client_digest=client_digest,
        request_hash=request_hash,
        nonce=NONCE,
        response_body=RESPONSE_BODY,
        issued_at=cb.DEFAULT_ISSUED_AT,
        hash_mode="jcs",
    )
    h_origin = origin_env["response_hash"]

    # Gateway re-serializes: reorder top-level keys, content unchanged.
    reordered = cb.reserialize(
        RESPONSE_BODY, key_order=["model", "object", "id", "choices", "usage"]
    )
    assert reordered != RESPONSE_BODY  # bytes changed
    # jcs anchor is stable across the reorder.
    assert response_hash(reordered, hash_mode="jcs") == h_origin

    relay_env = cb.build_relay_envelope(
        private_key=RELAY0_KEY,
        key_id=RELAY0_KEY_ID,
        deployment_id=RELAY0_DEP,
        model=MODEL,
        requested_model=None,
        client_digest=client_digest,
        request_hash=request_hash,
        nonce=NONCE,
        upstream_envelope=origin_env,
        received_hash=h_origin,
        issued_at=cb.DEFAULT_ISSUED_AT + 1,
        hash_mode="jcs",
        emitted_response_hash=response_hash(reordered, hash_mode="jcs"),
    )
    body = set_top_level_member(reordered, "llm_signature",
                               canonical_envelope_bytes(relay_env))
    registry = _registry_for(
        ORIGIN_DEP, ORIGIN_KEY, ORIGIN_KEY_ID,
        [(RELAY0_DEP, RELAY0_KEY, RELAY0_KEY_ID)],
    )
    result = verify_response(
        REQUEST_BODY, body, relay_env, registry,
        client_nonce=NONCE, now=NOW, replay_cache=set(),
    )
    assert result.status == "valid", result.message
    assert result.severity == "green"
    assert result.attribution.verdict == "origin"


# --- 4. mixed chain: origin bytes + relay jcs verifies -----------------------

def test_mixed_bytes_origin_jcs_relay_verifies():
    """The demo shape: origin seals bytes; a LiteLLM relay re-serializes and
    re-signs jcs. Honest chain → green. (Relay-side content tampering in a
    mixed chain is a disclosed limitation — §10 — not caught here.)"""
    client_digest = cb.sha256_hex(REQUEST_BODY)
    request_hash = cb.sha256_hex(REQUEST_BODY)

    origin_env = cb.build_origin_envelope(
        private_key=ORIGIN_KEY,
        key_id=ORIGIN_KEY_ID,
        deployment_id=ORIGIN_DEP,
        model=MODEL,
        client_digest=client_digest,
        request_hash=request_hash,
        nonce=NONCE,
        response_body=RESPONSE_BODY,
        issued_at=cb.DEFAULT_ISSUED_AT,
        hash_mode="bytes",
    )
    h_origin = origin_env["response_hash"]  # bytes seal

    # Relay re-serializes AND injects provider_specific_fields (LiteLLM rewrite).
    transformed = cb.reserialize(
        RESPONSE_BODY,
        key_order=["model", "object", "id", "choices", "usage"],
        inject_choices_fields={},
    )
    relay_env = cb.build_relay_envelope(
        private_key=RELAY0_KEY,
        key_id=RELAY0_KEY_ID,
        deployment_id=RELAY0_DEP,
        model=MODEL,
        requested_model=None,
        client_digest=client_digest,
        request_hash=request_hash,
        nonce=NONCE,
        upstream_envelope=origin_env,
        received_hash=h_origin,
        issued_at=cb.DEFAULT_ISSUED_AT + 1,
        hash_mode="jcs",
        emitted_response_hash=response_hash(transformed, hash_mode="jcs"),
    )
    body = set_top_level_member(transformed, "llm_signature",
                               canonical_envelope_bytes(relay_env))
    registry = _registry_for(
        ORIGIN_DEP, ORIGIN_KEY, ORIGIN_KEY_ID,
        [(RELAY0_DEP, RELAY0_KEY, RELAY0_KEY_ID)],
    )
    result = verify_response(
        REQUEST_BODY, body, relay_env, registry,
        client_nonce=NONCE, now=NOW, replay_cache=set(),
    )
    assert result.status == "valid", result.message
    assert result.severity == "green"


# --- 5. jcs final-body tamper is caught -------------------------------------

def test_jcs_final_body_tamper_detected():
    """Tampering the final body under a jcs seal → outermost seal mismatch."""
    client_digest = cb.sha256_hex(REQUEST_BODY)
    request_hash = cb.sha256_hex(REQUEST_BODY)
    origin_env = cb.build_origin_envelope(
        private_key=ORIGIN_KEY,
        key_id=ORIGIN_KEY_ID,
        deployment_id=ORIGIN_DEP,
        model=MODEL,
        client_digest=client_digest,
        request_hash=request_hash,
        nonce=NONCE,
        response_body=RESPONSE_BODY,
        issued_at=cb.DEFAULT_ISSUED_AT,
        hash_mode="jcs",
    )
    body = set_top_level_member(RESPONSE_BODY, "llm_signature",
                               canonical_envelope_bytes(origin_env))
    registry = _registry_for(ORIGIN_DEP, ORIGIN_KEY, ORIGIN_KEY_ID, [])
    # Tamper the content (not the signature) after signing.
    tampered = cb.tamper_body(body, b'"Hello!"', b'"Hola!"')
    result = verify_response(
        REQUEST_BODY, tampered, origin_env, registry,
        client_nonce=NONCE, now=NOW, replay_cache=set(),
    )
    assert result.status == "invalid"
    assert result.code == ERR_CHAIN_HASH_MISMATCH


# --- 6. body-envelope channel (v0.7 / ADR-020) -------------------------------

def _origin_config(hash_mode):
    return OriginSigningConfig(
        private_key=ORIGIN_KEY,
        key_id=ORIGIN_KEY_ID,
        deployment_id=ORIGIN_DEP,
        model=MODEL,
        hash_mode=hash_mode,
    )


def _binding(config):
    return resolve_request_binding(
        nonce_header=NONCE,
        digest_header=cb.sha256_hex(REQUEST_BODY),
        request_body=REQUEST_BODY,
        config=config,
    )


def test_body_envelope_jcs_round_trip_verifies():
    """Origin signs jcs and embeds the envelope in the body's top-level
    llm_signature (the only channel that survives a LiteLLM hop). A single-origin
    chain with the embedded body must verify green."""
    config = _origin_config("jcs")
    binding = _binding(config)
    signed_env = sign_origin_response_envelope(
        binding=binding, response_body=RESPONSE_BODY, config=config,
        issued_at=cb.DEFAULT_ISSUED_AT,
    )
    assert signed_env["hash_mode"] == "jcs"
    assert "sig" in signed_env

    # Embed the signed envelope as the top-level llm_signature member.
    body = set_top_level_member(
        RESPONSE_BODY, "llm_signature", canonical_envelope_bytes(signed_env)
    )
    assert b'"llm_signature"' in body

    registry = _registry_for(ORIGIN_DEP, ORIGIN_KEY, ORIGIN_KEY_ID, [])
    result = verify_response(
        REQUEST_BODY, body, signed_env, registry,
        client_nonce=NONCE, now=NOW, replay_cache=set(),
    )
    assert result.status == "valid", result.message
    assert result.severity == "green"
    assert result.attribution.verdict == "origin"


def test_header_and_body_channels_sign_same_envelope():
    """The header channel and the body-envelope channel must produce the SAME
    signed envelope (one signature, two delivery channels)."""
    config = _origin_config("jcs")
    binding = _binding(config)
    header = sign_origin_response(
        binding=binding, response_body=RESPONSE_BODY, config=config,
        issued_at=cb.DEFAULT_ISSUED_AT,
    )
    signed_env = sign_origin_response_envelope(
        binding=binding, response_body=RESPONSE_BODY, config=config,
        issued_at=cb.DEFAULT_ISSUED_AT,
    )
    from envelope import decode_header

    assert decode_header(header) == signed_env


def test_body_envelope_bytes_mode_strip_is_byte_exact():
    """bytes mode + body envelope: stripping the embedded llm_signature must
    recover the exact signed content bytes (G22 byte-level sealing holds for the
    origin's own body channel)."""
    config = _origin_config("bytes")
    binding = _binding(config)
    signed_env = sign_origin_response_envelope(
        binding=binding, response_body=RESPONSE_BODY, config=config,
        issued_at=cb.DEFAULT_ISSUED_AT,
    )
    body = set_top_level_member(
        RESPONSE_BODY, "llm_signature", canonical_envelope_bytes(signed_env)
    )
    from sealing import strip_top_level_member

    recovered = strip_top_level_member(body, "llm_signature", required=True)
    assert recovered == RESPONSE_BODY  # byte-exact round-trip