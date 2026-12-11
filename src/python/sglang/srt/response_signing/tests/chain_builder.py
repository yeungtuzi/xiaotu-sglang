"""Simulated multi-hop signed chain for offline tests + protocol vectors.

Production signs via the sglang origin (response HEADER) + litellm relays (body
``llm_signature``); this module simulates that chain offline so the verifier and
the attack matrix can run without a live engine. Private keys are injectable (a
fixed 32-byte seed ⇒ deterministic vectors); omit them for random throwaway keys.

Chain shape (innermost → outermost): ``E_origin`` signs the body in a header;
each relay computes ``response_hash``/``child_hash`` over the body it received,
sets ``parent`` to the upstream envelope's canonical JSON, signs, and REPLACES
the body's top-level ``llm_signature``. Because every relay strips only
``llm_signature`` when hashing, all layers share ``H = sha256(body_without_sig)``.
"""

from __future__ import annotations

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from canonical import canonicalize_bytes
from envelope import (
    PROTOCOL_VERSION,
    ROLE_ORIGIN,
    ROLE_RELAY,
    canonical_envelope_bytes,
    encode_header,
)
from hashing import sha256_hex
from registry import DeploymentRecord, Registry, SigningKey
from sealing import response_hash, set_top_level_member
from signing import (
    generate_key,
    public_key_of,
    public_key_to_pem,
    sign_envelope,
    spki_sha256_hex,
)

ALG = "ed25519"
DEFAULT_NONCE = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6"
DEFAULT_ISSUED_AT = 1764891234


def fixed_key(seed_byte: int) -> Ed25519PrivateKey:
    """Deterministic Ed25519 key from a 32-byte seed (all ``seed_byte``)."""
    return Ed25519PrivateKey.from_private_bytes(bytes([seed_byte]) * 32)


def key_record(key_id: str, private_key, valid_until: str = "2030-01-01T00:00:00Z"):
    public_key = public_key_of(private_key)
    return SigningKey(
        key_id=key_id,
        alg=ALG,
        spki_sha256=spki_sha256_hex(public_key),
        valid_until=valid_until,
        spki_pem=public_key_to_pem(public_key),
    )


def build_origin_envelope(
    *,
    private_key,
    key_id: str,
    deployment_id: str,
    model: str,
    client_digest: str,
    request_hash: str,
    nonce: str,
    response_body: bytes,
    issued_at: int,
    hash_mode: str = "bytes",
) -> dict:
    envelope = {
        "v": PROTOCOL_VERSION,
        "alg": ALG,
        "key_id": key_id,
        "role": ROLE_ORIGIN,
        "deployment_id": deployment_id,
        "model": model,
        "client_digest": client_digest,
        "request_hash": request_hash,
        "nonce": nonce,
        "response_hash": response_hash(response_body, hash_mode=hash_mode),
        "issued_at": issued_at,
    }
    # hash_mode is optional (§5.2 v0.7): emit only for non-default modes so
    # bytes-mode envelopes stay byte-identical to v0.6.
    if hash_mode != "bytes":
        envelope["hash_mode"] = hash_mode
    envelope["sig"] = sign_envelope(envelope, private_key)
    return envelope


def build_relay_envelope(
    *,
    private_key,
    key_id: str,
    deployment_id: str,
    model: str,
    requested_model,
    client_digest: str,
    request_hash: str,
    nonce: str,
    upstream_envelope: dict,
    received_hash: str,
    issued_at: int,
    hash_mode: str = "bytes",
    emitted_response_hash: str | None = None,
) -> dict:
    """Build a signed relay envelope.

    ``received_hash`` is what the relay recorded from upstream (→ ``child_hash``
    and, in the byte-preserving default, also ``response_hash``). For a relay
    that re-serializes the body and declares ``hash_mode="jcs"``, pass
    ``emitted_response_hash`` = the jcs hash of the body it is about to emit;
    ``response_hash`` then differs from ``child_hash`` legitimately (mixed-mode
    content anchoring, §5.2bis).
    """
    envelope = {
        "v": PROTOCOL_VERSION,
        "alg": ALG,
        "key_id": key_id,
        "role": ROLE_RELAY,
        "deployment_id": deployment_id,
        "model": model,
        "client_digest": client_digest,
        "request_hash": request_hash,
        "nonce": nonce,
        "response_hash": (
            received_hash if emitted_response_hash is None else emitted_response_hash
        ),
        "issued_at": issued_at,
        "child_hash": received_hash,
        "parent": canonical_envelope_bytes(upstream_envelope).decode("utf-8"),
    }
    # requested_model is optional (§4 whitelist): omit it entirely when absent
    # rather than emitting null (a null would fail structural validation).
    if requested_model is not None:
        envelope["requested_model"] = requested_model
    if hash_mode != "bytes":
        envelope["hash_mode"] = hash_mode
    envelope["sig"] = sign_envelope(envelope, private_key)
    return envelope


def build_chain(
    request_body: bytes,
    response_body: bytes,
    *,
    origin_key,
    origin_key_id: str,
    origin_deployment: str,
    model: str,
    relay_specs,
    nonce: str = DEFAULT_NONCE,
    request_hash: str | None = None,
    issued_at_base: int = DEFAULT_ISSUED_AT,
    requested_model=None,
) -> dict:
    """Simulate origin + relays signing a response.

    ``relay_specs`` is a list of ``(private_key, key_id, deployment_id)`` from
    the innermost relay (closest to origin) to the outermost. Returns a dict:

    - ``body``: the final response body (outermost ``llm_signature`` in place);
    - ``outermost``: ``E0`` (the envelope the client verifies first);
    - ``header``: the origin's ``X-LLM-Signature`` header value;
    - ``envelopes``: ``[E0, E1, ..., Ek]`` outermost-first (verify order);
    - ``registry``: a ``Registry`` binding every deployment used;
    - ``request_body`` / ``response_body`` / ``request_hash`` / ``nonce`` /
      ``client_digest``: the inputs, for the verifier call.
    """
    client_digest = sha256_hex(request_body)
    if request_hash is None:
        # No request rewrite: the engine saw the same bytes the client sent.
        request_hash = sha256_hex(request_body)

    registry = Registry()

    # Origin signs → header; the body is NOT modified by the origin.
    origin_envelope = build_origin_envelope(
        private_key=origin_key,
        key_id=origin_key_id,
        deployment_id=origin_deployment,
        model=model,
        client_digest=client_digest,
        request_hash=request_hash,
        nonce=nonce,
        response_body=response_body,
        issued_at=issued_at_base,
    )
    registry.add_deployment(
        DeploymentRecord(
            deployment_id=origin_deployment,
            role=ROLE_ORIGIN,
            model=model,
            signing_keys=[key_record(origin_key_id, origin_key)],
            signs_every_response=True,
        )
    )
    header = encode_header(origin_envelope)
    body = response_body

    inner_to_outer = [origin_envelope]
    upstream = origin_envelope

    # Relays, innermost first. Each sees the body (possibly carrying an inner
    # llm_signature), hashes what it received, re-signs, and replaces the field.
    for offset, (relay_key, relay_key_id, relay_deployment) in enumerate(relay_specs):
        received_hash = response_hash(body)
        relay_envelope = build_relay_envelope(
            private_key=relay_key,
            key_id=relay_key_id,
            deployment_id=relay_deployment,
            model=model,
            requested_model=requested_model,
            client_digest=client_digest,
            request_hash=request_hash,
            nonce=nonce,
            upstream_envelope=upstream,
            received_hash=received_hash,
            issued_at=issued_at_base + 1 + offset,  # monotonic: outer ≥ inner
        )
        body = set_top_level_member(
            body, "llm_signature", canonical_envelope_bytes(relay_envelope)
        )
        registry.add_deployment(
            DeploymentRecord(
                deployment_id=relay_deployment,
                role=ROLE_RELAY,
                model=model,
                signing_keys=[key_record(relay_key_id, relay_key)],
                signs_every_response=True,
            )
        )
        inner_to_outer.append(relay_envelope)
        upstream = relay_envelope

    return {
        "body": body,
        "outermost": inner_to_outer[-1],
        "header": header,
        "envelopes": list(reversed(inner_to_outer)),  # outermost-first
        "registry": registry,
        "request_body": request_body,
        "response_body": response_body,
        "request_hash": request_hash,
        "nonce": nonce,
        "client_digest": client_digest,
    }


# --- attack helpers (used by the attack-matrix tests) ------------------------

def tamper_body(body: bytes, old: bytes, new: bytes) -> bytes:
    """Replace ``old`` with ``new`` in a signed body WITHOUT re-signing."""
    assert old in body, "tamper anchor not found"
    return body.replace(old, new, 1)


def reserialize(body: bytes, *, key_order=None, inject_choices_fields=None) -> bytes:
    """Mimic a gateway (LiteLLM 1.112.2) that deserializes→reserializes a body.

    This changes the BYTES (top-level key order, and optionally injects
    ``provider_specific_fields`` into each choice) while — when only ``key_order``
    is given — preserving the JSON CONTENT. Used to prove that a ``jcs``
    (content-anchor) seal survives re-serialization while a ``bytes`` seal does
    not. Returns compact JSON bytes (no top-level ``llm_signature`` handling —
    the caller strips/replaces that separately).
    """
    import json

    from wire import parse_json_strict

    obj = parse_json_strict(body)
    if inject_choices_fields is not None and isinstance(obj, dict):
        choices = obj.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if isinstance(choice, dict):
                    choice["provider_specific_fields"] = inject_choices_fields
    if key_order is not None and isinstance(obj, dict):
        ordered = {k: obj[k] for k in key_order if k in obj}
        ordered.update({k: v for k, v in obj.items() if k not in ordered})
        obj = ordered
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def drop_outermost_envelope(chain_result: dict) -> dict:
    """Simulate a relay stripping the outermost envelope (self-removal).

    Returns a copy whose ``outermost``/``envelopes`` skip E0, modeling a chain
    that is one hop shorter than declared (strip detection via §16).
    """
    stripped = dict(chain_result)
    stripped["envelopes"] = chain_result["envelopes"][1:]
    stripped["outermost"] = chain_result["envelopes"][1]
    return stripped