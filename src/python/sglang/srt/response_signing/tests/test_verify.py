"""Attack-matrix + happy-path tests for the §6 verifier (M1.5).

Covers: a compliant three-hop chain verifies green; content tamper, replay,
signature forgery, envelope strip, request mismatch, staleness, unknown/
unregistered deployments, policy violation, depth overflow, and cross-layer
inconsistency each produce the exact §9 code. Also exercises §10bis
attribution — including localizing a tamper to a specific relay hop.
"""

from datetime import datetime, timezone

import pytest

import chain_builder as cb
from envelope import (
    ROLE_ORIGIN,
    ROLE_RELAY,
    canonical_envelope_bytes,
    validate_envelope,
)
from errors import (
    ERR_BAD_SIGNATURE,
    ERR_CHAIN_HASH_MISMATCH,
    ERR_CHAIN_MISMATCH,
    ERR_CHAIN_TRUNCATED,
    ERR_DEPLOYMENT_UNKNOWN,
    ERR_DEPTH_EXCEEDED,
    ERR_ORIGIN_MISSING,
    ERR_POLICY_VIOLATION,
    ERR_REPLAY,
    ERR_REQUEST_MISMATCH,
    ERR_STALE,
    ERR_UNKNOWN_FIELD,
    ERR_UNSUPPORTED,
    SignatureError,
)
from hashing import sha256_hex
from registry import DeploymentRecord, Registry
from sealing import response_hash, set_top_level_member
from signing import sign_envelope
from verify import format_verification, verify_response

MODEL = "qwen3-0.6b"
REQUEST_BODY = (
    b'{"model":"qwen3-0.6b","messages":[{"role":"user","content":"hi"}],'
    b'"max_tokens":16}'
)
RESPONSE_BODY = (
    b'{"id":"chatcmpl-1","object":"chat.completion","model":"qwen3-0.6b",'
    b'"choices":[{"index":0,"message":{"role":"assistant","content":"Hello!"},'
    b'"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":3,'
    b'"total_tokens":13}}'
)
ORIGIN_DEP = "origin-a100"
RELAY1_DEP = "relay-a100-litellm"
RELAY0_DEP = "relay-harness-litellm"
ORIGIN_KEY_ID = "origin-key-01"
RELAY1_KEY_ID = "relay1-key-01"
RELAY0_KEY_ID = "relay0-key-01"

NOW = datetime.fromtimestamp(cb.DEFAULT_ISSUED_AT, timezone.utc)
ORIGIN_KEY = cb.fixed_key(1)
RELAY1_KEY = cb.fixed_key(2)
RELAY0_KEY = cb.fixed_key(3)
NONCE = cb.DEFAULT_NONCE


def make_chain(**overrides):
    return cb.build_chain(
        REQUEST_BODY,
        RESPONSE_BODY,
        origin_key=ORIGIN_KEY,
        origin_key_id=ORIGIN_KEY_ID,
        origin_deployment=ORIGIN_DEP,
        model=MODEL,
        relay_specs=[
            (RELAY1_KEY, RELAY1_KEY_ID, RELAY1_DEP),
            (RELAY0_KEY, RELAY0_KEY_ID, RELAY0_DEP),
        ],
        **overrides,
    )


def verify(chain, **overrides):
    kwargs = dict(client_nonce=chain["nonce"], now=NOW, replay_cache=set())
    kwargs.update(overrides)
    return verify_response(
        chain["request_body"],
        chain["body"],
        chain["outermost"],
        chain["registry"],
        **kwargs,
    )


# --- happy path --------------------------------------------------------------

def test_valid_three_hop_chain():
    result = verify(make_chain())
    assert result.status == "valid"
    assert result.severity == "green"
    assert result.code is None
    assert result.depth == 3
    assert result.response_hash == response_hash(RESPONSE_BODY)
    assert len(result.layers) == 3
    assert all(layer.status == "pass" for layer in result.layers)
    assert result.attribution.verdict == "origin"
    assert result.attribution.matches == [True, True, True]


def test_format_verification_smoke():
    text = format_verification(verify(make_chain()))
    assert "valid" in text
    assert "origin" in text  # attribution evidence line


# --- content tamper + attribution -------------------------------------------

def test_tamper_content_chain_hash_mismatch():
    chain = make_chain()
    tampered = cb.tamper_body(chain["body"], b'"Hello!"', b'"Hola!"')
    result = verify_response(
        chain["request_body"], tampered, chain["outermost"], chain["registry"],
        client_nonce=chain["nonce"], now=NOW, replay_cache=set(),
    )
    assert result.status == "invalid"
    assert result.code == ERR_CHAIN_HASH_MISMATCH
    # No envelope covers the altered bytes → unattributable (content untrusted).
    assert result.attribution.verdict == "unattributable"
    assert result.attribution.matches == [False, False, False]


def test_tamper_at_relay_localizes_to_that_hop():
    """Relay1 signs tampered content but keeps child_hash of what it received;
    §10bis narrows evidence to relay1 (boundary j=1)."""
    client_digest = sha256_hex(REQUEST_BODY)
    request_hash = sha256_hex(REQUEST_BODY)
    content_origin = RESPONSE_BODY
    content_tampered = cb.tamper_body(content_origin, b'"Hello!"', b'"Hola!"')
    h_origin = response_hash(content_origin)
    h_tampered = response_hash(content_tampered)

    origin_env = cb.build_origin_envelope(
        private_key=ORIGIN_KEY, key_id=ORIGIN_KEY_ID, deployment_id=ORIGIN_DEP,
        model=MODEL, client_digest=client_digest, request_hash=request_hash,
        nonce=NONCE, response_body=content_origin, issued_at=cb.DEFAULT_ISSUED_AT,
    )
    # Relay1 forwards tampered content: response_hash = tampered, child_hash = origin.
    relay1_env = cb.build_relay_envelope(
        private_key=RELAY1_KEY, key_id=RELAY1_KEY_ID, deployment_id=RELAY1_DEP,
        model=MODEL, requested_model=None, client_digest=client_digest,
        request_hash=request_hash, nonce=NONCE, upstream_envelope=origin_env,
        received_hash=h_origin, issued_at=cb.DEFAULT_ISSUED_AT + 1,
    )
    relay1_env["response_hash"] = h_tampered
    relay1_env.pop("sig")
    relay1_env["sig"] = sign_envelope(relay1_env, RELAY1_KEY)

    # Relay0 honestly forwards the tampered content.
    relay0_env = cb.build_relay_envelope(
        private_key=RELAY0_KEY, key_id=RELAY0_KEY_ID, deployment_id=RELAY0_DEP,
        model=MODEL, requested_model=None, client_digest=client_digest,
        request_hash=request_hash, nonce=NONCE, upstream_envelope=relay1_env,
        received_hash=h_tampered, issued_at=cb.DEFAULT_ISSUED_AT + 2,
    )
    body = set_top_level_member(
        content_tampered, "llm_signature", canonical_envelope_bytes(relay0_env)
    )
    registry = Registry()
    for dep, role, kid, key in (
        (ORIGIN_DEP, ROLE_ORIGIN, ORIGIN_KEY_ID, ORIGIN_KEY),
        (RELAY1_DEP, ROLE_RELAY, RELAY1_KEY_ID, RELAY1_KEY),
        (RELAY0_DEP, ROLE_RELAY, RELAY0_KEY_ID, RELAY0_KEY),
    ):
        registry.add_deployment(DeploymentRecord(
            deployment_id=dep, role=role, model=MODEL,
            signing_keys=[cb.key_record(kid, key)], signs_every_response=True,
        ))

    result = verify_response(
        REQUEST_BODY, body, relay0_env, registry,
        client_nonce=NONCE, now=NOW, replay_cache=set(),
    )
    assert result.status == "invalid"
    assert result.code == ERR_CHAIN_HASH_MISMATCH
    assert result.attribution.verdict == "relay"
    assert result.attribution.boundary == 1  # relay1, outermost-first index
    assert result.attribution.matches == [True, True, False]


# --- replay -------------------------------------------------------------------

def test_replay_detected():
    chain = make_chain()
    cache = set()
    first = verify(chain, replay_cache=cache)
    assert first.status == "valid"
    assert cache  # (key_id, nonce) pairs recorded
    second = verify(chain, replay_cache=cache)
    assert second.status == "invalid"
    assert second.code == ERR_REPLAY


# --- signature forgery --------------------------------------------------------

def test_bad_signature_outermost():
    chain = make_chain()
    forged_key = cb.fixed_key(99)
    outermost = dict(chain["outermost"])
    outermost.pop("sig")
    outermost["sig"] = sign_envelope(outermost, forged_key)  # valid format, wrong key
    result = verify_response(
        chain["request_body"], chain["body"], outermost, chain["registry"],
        client_nonce=chain["nonce"], now=NOW, replay_cache=set(),
    )
    assert result.status == "invalid"
    assert result.code == ERR_BAD_SIGNATURE


# --- request binding ----------------------------------------------------------

def test_request_mismatch_wrong_body():
    chain = make_chain()
    result = verify_response(
        b'{"different":"request"}', chain["body"], chain["outermost"],
        chain["registry"], client_nonce=chain["nonce"], now=NOW, replay_cache=set(),
    )
    assert result.code == ERR_REQUEST_MISMATCH


def test_request_mismatch_wrong_nonce():
    chain = make_chain()
    result = verify_response(
        chain["request_body"], chain["body"], chain["outermost"], chain["registry"],
        client_nonce="f" * 32, now=NOW, replay_cache=set(),
    )
    assert result.code == ERR_REQUEST_MISMATCH


# --- staleness -----------------------------------------------------------------

def test_stale_outside_window():
    chain = make_chain()
    future = datetime.fromtimestamp(cb.DEFAULT_ISSUED_AT + 1000, timezone.utc)
    result = verify(chain, now=future)
    assert result.status == "invalid"
    assert result.code == ERR_STALE


# --- registry / trust store ---------------------------------------------------

def test_deployment_unknown_is_degraded_not_reject():
    chain = make_chain()
    registry = Registry()  # relays only; origin absent → 🟡
    for dep, kid, key in ((RELAY1_DEP, RELAY1_KEY_ID, RELAY1_KEY),
                          (RELAY0_DEP, RELAY0_KEY_ID, RELAY0_KEY)):
        registry.add_deployment(DeploymentRecord(
            deployment_id=dep, role=ROLE_RELAY, model=MODEL,
            signing_keys=[cb.key_record(kid, key)], signs_every_response=True,
        ))
    result = verify_response(
        chain["request_body"], chain["body"], chain["outermost"], registry,
        client_nonce=chain["nonce"], now=NOW, replay_cache=set(),
    )
    assert result.status == "degraded"
    assert result.severity == "yellow"
    assert result.code == ERR_DEPLOYMENT_UNKNOWN


# --- §16 policy + strip detection --------------------------------------------

def test_policy_violation_when_unsigned_and_declared():
    result = verify_response(
        REQUEST_BODY, RESPONSE_BODY, None, Registry(), signs_every_response=True,
    )
    assert result.status == "invalid"
    assert result.code == ERR_POLICY_VIOLATION
    # No policy declaration → "unsigned" is not a violation.
    result2 = verify_response(
        REQUEST_BODY, RESPONSE_BODY, None, Registry(), signs_every_response=False,
    )
    assert result2.status == "degraded"
    assert result2.code is None


def test_chain_truncated_on_strip():
    chain = make_chain()
    stripped = cb.drop_outermost_envelope(chain)  # one hop shorter than declared
    result = verify_response(
        stripped["request_body"], stripped["body"], stripped["outermost"],
        stripped["registry"], client_nonce=stripped["nonce"], now=NOW,
        replay_cache=set(), expected_min_depth=3,
    )
    assert result.status == "invalid"
    assert result.code == ERR_CHAIN_TRUNCATED


def test_depth_exceeded():
    relay_specs = [
        (cb.fixed_key(10 + i), f"relay{i}-key", f"relay-{i}") for i in range(10)
    ]
    chain = cb.build_chain(
        REQUEST_BODY, RESPONSE_BODY, origin_key=ORIGIN_KEY,
        origin_key_id=ORIGIN_KEY_ID, origin_deployment=ORIGIN_DEP, model=MODEL,
        relay_specs=relay_specs,
    )
    result = verify_response(
        chain["request_body"], chain["body"], chain["outermost"], chain["registry"],
        client_nonce=chain["nonce"], now=NOW, replay_cache=set(),
    )
    assert result.status == "invalid"
    assert result.code == ERR_DEPTH_EXCEEDED


# --- structural envelope checks ----------------------------------------------

def test_unknown_field_rejected():
    chain = make_chain()
    outermost = dict(chain["outermost"])
    outermost["extra_field"] = "x"
    result = verify_response(
        chain["request_body"], chain["body"], outermost, chain["registry"],
        client_nonce=chain["nonce"], now=NOW, replay_cache=set(),
    )
    assert result.code == ERR_UNKNOWN_FIELD


def test_unsupported_version_rejected():
    chain = make_chain()
    outermost = dict(chain["outermost"])
    outermost["v"] = 2
    result = verify_response(
        chain["request_body"], chain["body"], outermost, chain["registry"],
        client_nonce=chain["nonce"], now=NOW, replay_cache=set(),
    )
    assert result.code == ERR_UNSUPPORTED


def test_chain_mismatch_nonce_diverges():
    chain = make_chain()
    outermost = dict(chain["outermost"])
    outermost.pop("sig")
    outermost["nonce"] = "f" * 32  # diverges from inner layers
    outermost["sig"] = sign_envelope(outermost, RELAY0_KEY)  # own sig stays valid
    result = verify_response(
        chain["request_body"], chain["body"], outermost, chain["registry"],
        client_nonce=chain["nonce"], now=NOW, replay_cache=set(),
    )
    assert result.code == ERR_CHAIN_MISMATCH


def test_origin_must_not_carry_parent():
    envelope = cb.build_origin_envelope(
        private_key=ORIGIN_KEY, key_id=ORIGIN_KEY_ID, deployment_id=ORIGIN_DEP,
        model=MODEL, client_digest=sha256_hex(REQUEST_BODY),
        request_hash=sha256_hex(REQUEST_BODY), nonce=NONCE,
        response_body=RESPONSE_BODY, issued_at=cb.DEFAULT_ISSUED_AT,
    )
    envelope["parent"] = canonical_envelope_bytes(envelope).decode("utf-8")
    with pytest.raises(SignatureError) as excinfo:
        validate_envelope(envelope, require_sig=True)
    assert excinfo.value.code == ERR_ORIGIN_MISSING