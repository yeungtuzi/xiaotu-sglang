"""Shared test helpers: deterministic, structurally-valid envelopes.

The values are chosen so a chain built from them is *compliant* (cross-layer
consistency + chain-hash equality + issued_at monotonicity), which keeps them
usable both for structural tests and (later) for the full §6 verification tests.
"""

import hashlib

# A fixed, clearly-valid 32-lowercase-hex nonce (§5.1).
NONCE = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6"

# Shared digest values for a compliant chain.
CLIENT_DIGEST = "sha256:" + hashlib.sha256(b"client-request").hexdigest()
REQUEST_HASH = "sha256:" + hashlib.sha256(b"engine-request").hexdigest()
RESPONSE_HASH = "sha256:" + hashlib.sha256(b"response-body").hexdigest()


def make_origin_envelope(**overrides):
    """A structurally-valid origin envelope (no parent / no child_hash)."""
    envelope = {
        "v": 1,
        "alg": "ed25519",
        "key_id": "origin-key-01",
        "role": "origin",
        "deployment_id": "origin-deploy-01",
        "model": "qwen3-0.6b",
        "client_digest": CLIENT_DIGEST,
        "request_hash": REQUEST_HASH,
        "nonce": NONCE,
        "response_hash": RESPONSE_HASH,
        "issued_at": 1764891234,
    }
    envelope.update(overrides)
    return envelope


def make_relay_envelope(parent, **overrides):
    """A structurally-valid relay envelope (parent + child_hash present).

    ``parent`` must be a canonicalized string (the upstream envelope).
    """
    envelope = {
        "v": 1,
        "alg": "ed25519",
        "key_id": "relay-key-01",
        "role": "relay",
        "deployment_id": "relay-deploy-01",
        "model": "qwen3-0.6b",
        "requested_model": "qwen3-0.6b-alias",
        "client_digest": CLIENT_DIGEST,
        "request_hash": REQUEST_HASH,
        "nonce": NONCE,
        "response_hash": RESPONSE_HASH,
        "issued_at": 1764891300,  # >= origin (chain monotonicity, §6 step 7b)
        "child_hash": RESPONSE_HASH,  # compliant: child_hash == response_hash == H
        "parent": parent,
    }
    envelope.update(overrides)
    return envelope