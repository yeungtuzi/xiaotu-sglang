"""Run the shared protocol vectors against the Python reference implementation.

This is the interoperability contract: the TypeScript DSH-plugin verifier (M2)
must reproduce every value in ``vectors/protocol_vectors.json`` byte-for-byte.
Here we pin the Python reference side so a regression in canonicalization,
hashing, or signing is caught before it can diverge from the TS verifier.
"""

from __future__ import annotations

import json
import os

import pytest

from canonical import canonicalize
from envelope import build_sign_input
from hashing import sha256_hex
from sealing import response_hash
from signing import (
    Ed25519PrivateKey,
    load_public_key_from_pem,
    sign_envelope,
    verify_envelope,
)

VECTORS_PATH = os.path.join(
    os.path.dirname(__file__), "..", "vectors", "protocol_vectors.json"
)

with open(VECTORS_PATH, encoding="utf-8") as _handle:
    VECTORS = json.load(_handle)


def _private_key(seed_hex: str) -> Ed25519PrivateKey:
    return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(seed_hex))


def _public_key(pem: str):
    return load_public_key_from_pem(pem.encode("ascii"))


def _vector_id(vector):
    return vector["id"]


# --- canonicalization ---------------------------------------------------------

@pytest.mark.parametrize("vector", VECTORS["canonical"], ids=_vector_id)
def test_canonical_vector(vector):
    assert canonicalize(vector["input"]) == vector["expected"]


# --- hashing ------------------------------------------------------------------

@pytest.mark.parametrize("vector", VECTORS["hash"], ids=_vector_id)
def test_hash_vector(vector):
    body = bytes.fromhex(vector["body_hex"])
    if vector["id"] == "sha256_hex_basic":
        assert sha256_hex(body) == vector["expected"]
    else:
        assert (
            response_hash(
                body, vector["encoding"], hash_mode=vector.get("hash_mode", "bytes")
            )
            == vector["expected"]
        )


# --- signing (positive) -------------------------------------------------------

@pytest.mark.parametrize("vector", VECTORS["signature"], ids=_vector_id)
def test_signature_vector(vector):
    private_key = _private_key(vector["private_key_seed_hex"])
    public_key = _public_key(vector["public_key_pem"])
    envelope = vector["envelope"]

    # The canonical §4 sign input must match byte-for-byte. This pins BOTH the
    # canonicalization and the field-selection rule for the TS verifier.
    sign_input = canonicalize(build_sign_input(envelope)).encode("utf-8")
    assert sign_input.hex() == vector["sign_input_hex"]

    # Signing reproduces the pinned signature (Ed25519 is deterministic).
    assert sign_envelope(envelope, private_key) == vector["expected_sig_b64url"]

    # The pinned signature verifies against the pinned public key.
    signed = {**envelope, "sig": vector["expected_sig_b64url"]}
    assert verify_envelope(signed, public_key)


# --- signing (negative) -------------------------------------------------------

@pytest.mark.parametrize("vector", VECTORS["signature_negative"], ids=_vector_id)
def test_signature_negative_vector(vector):
    public_key = _public_key(vector["public_key_pem"])
    signed = {**vector["envelope"], "sig": vector["wrong_sig_b64url"]}
    assert not verify_envelope(signed, public_key)