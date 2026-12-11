"""Signature creation / verification — algorithm-agile dispatch (§4 P1, ADR-018).

The algorithm is chosen SOLELY by the envelope's ``alg`` field; signature bytes
are never inspected to infer it. This build ships ``ed25519`` (raw 64-byte
signature, base64url in the envelope ``sig``). ES256 is a documented extension
point: add it to ``envelope.SUPPORTED_ALGS`` and register a handler here.

Uses the audited ``cryptography`` package (not hand-rolled crypto).
"""

from __future__ import annotations

import hashlib

try:  # in-package import
    from .envelope import envelope_sign_input_bytes
    from .errors import ERR_UNSUPPORTED, SignatureError
    from .wire import b64url_decode, b64url_encode
except ImportError:  # standalone (tests put the module dir on sys.path)
    from envelope import envelope_sign_input_bytes
    from errors import ERR_UNSUPPORTED, SignatureError
    from wire import b64url_decode, b64url_encode

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)


# --- key handling ------------------------------------------------------------

def generate_key() -> Ed25519PrivateKey:
    """Generate a fresh Ed25519 private key."""
    return Ed25519PrivateKey.generate()


def public_key_of(private_key: Ed25519PrivateKey) -> Ed25519PublicKey:
    return private_key.public_key()


def private_key_to_pem(private_key: Ed25519PrivateKey) -> bytes:
    return private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def public_key_to_pem(public_key: Ed25519PublicKey) -> bytes:
    return public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )


def public_key_to_spki_der(public_key: Ed25519PublicKey) -> bytes:
    return public_key.public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )


def load_public_key_from_pem(pem: bytes) -> Ed25519PublicKey:
    return serialization.load_pem_public_key(pem)


def load_private_key_from_pem(pem: bytes) -> Ed25519PrivateKey:
    """Load an Ed25519 private key from PKCS#8 PEM (the ``--signing-key`` file)."""
    key = serialization.load_pem_private_key(pem, password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise TypeError(f"expected an Ed25519 private key, got {type(key).__name__}")
    return key


def spki_sha256_hex(public_key: Ed25519PublicKey) -> str:
    """SHA-256 (lowercase hex) of the SPKI DER — the registry pin (§8)."""
    return hashlib.sha256(public_key_to_spki_der(public_key)).hexdigest()


# --- algorithm dispatch ------------------------------------------------------

def _ed25519_sign(private_key: Ed25519PrivateKey, data: bytes) -> bytes:
    return private_key.sign(data)


def _ed25519_verify(public_key: Ed25519PublicKey, data: bytes, sig: bytes) -> bool:
    try:
        public_key.verify(sig, data)
        return True
    except InvalidSignature:
        return False


_SIGNERS = {"ed25519": _ed25519_sign}
_VERIFIERS = {"ed25519": _ed25519_verify}


def sign_envelope(envelope: dict, private_key: Ed25519PrivateKey) -> str:
    """Return the base64url signature over the envelope's §4 sign input.

    The caller attaches the result to ``envelope["sig"]``. Raises
    ``SignatureError(unsupported)`` if ``alg`` is not in the dispatch table.
    """
    alg = envelope.get("alg")
    signer = _SIGNERS.get(alg)
    if signer is None:
        raise SignatureError(ERR_UNSUPPORTED, f"cannot sign with alg {alg!r}", alg=alg)
    data = envelope_sign_input_bytes(envelope)
    return b64url_encode(signer(private_key, data))


def verify_envelope(envelope: dict, public_key: Ed25519PublicKey) -> bool:
    """Verify the envelope's ``sig`` against its §4 sign input.

    Returns False on a bad/missing/malformed signature; raises
    ``SignatureError(unsupported)`` only if ``alg`` is not dispatched.
    """
    alg = envelope.get("alg")
    verifier = _VERIFIERS.get(alg)
    if verifier is None:
        raise SignatureError(ERR_UNSUPPORTED, f"unsupported alg {alg!r}", alg=alg)
    sig_b64 = envelope.get("sig")
    if not isinstance(sig_b64, str):
        return False
    try:
        sig = b64url_decode(sig_b64)
    except ValueError:
        return False
    data = envelope_sign_input_bytes(envelope)
    return verifier(public_key, data, sig)