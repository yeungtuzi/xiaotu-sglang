import pytest
from cryptography.hazmat.primitives import serialization

from errors import ERR_UNSUPPORTED, SignatureError
from envelope import canonical_envelope_bytes
from helpers import make_origin_envelope, make_relay_envelope
from signing import (
    generate_key,
    load_public_key_from_pem,
    private_key_to_pem,
    public_key_of,
    public_key_to_pem,
    sign_envelope,
    spki_sha256_hex,
    verify_envelope,
)


def _sign(envelope, private_key):
    envelope["sig"] = sign_envelope(envelope, private_key)
    return envelope


def test_sign_verify_roundtrip():
    private_key = generate_key()
    public_key = public_key_of(private_key)
    envelope = _sign(make_origin_envelope(), private_key)
    assert verify_envelope(envelope, public_key) is True


def test_relay_sign_verify_roundtrip():
    private_key = generate_key()
    public_key = public_key_of(private_key)
    parent = canonical_envelope_bytes(make_origin_envelope()).decode("utf-8")
    envelope = _sign(make_relay_envelope(parent), private_key)
    assert verify_envelope(envelope, public_key) is True


def test_tampered_field_fails_verify():
    private_key = generate_key()
    public_key = public_key_of(private_key)
    envelope = _sign(make_origin_envelope(), private_key)
    envelope["response_hash"] = "sha256:" + "0" * 64  # tamper after signing
    assert verify_envelope(envelope, public_key) is False


def test_tampered_sig_fails_verify():
    private_key = generate_key()
    public_key = public_key_of(private_key)
    envelope = _sign(make_origin_envelope(), private_key)
    # Tamper the FIRST base64url character. The last character of a 64-byte
    # Ed25519 signature carries only trailing padding bits, so changing it can
    # decode to the same bytes; the first character is fully significant.
    sig = envelope["sig"]
    envelope["sig"] = ("B" if sig[0] != "B" else "C") + sig[1:]
    assert verify_envelope(envelope, public_key) is False


def test_wrong_key_fails_verify():
    envelope = _sign(make_origin_envelope(), generate_key())
    assert verify_envelope(envelope, public_key_of(generate_key())) is False


def test_missing_sig_fails_verify():
    envelope = make_origin_envelope()  # no sig attached
    assert verify_envelope(envelope, public_key_of(generate_key())) is False


def test_malformed_sig_fails_verify():
    envelope = make_origin_envelope()
    envelope["sig"] = "not*base64!!"
    assert verify_envelope(envelope, public_key_of(generate_key())) is False


def test_unsupported_alg_sign_raises():
    envelope = make_origin_envelope(alg="ES256")
    with pytest.raises(SignatureError) as excinfo:
        sign_envelope(envelope, generate_key())
    assert excinfo.value.code == ERR_UNSUPPORTED


def test_unsupported_alg_verify_raises():
    envelope = make_origin_envelope(alg="ES256")
    envelope["sig"] = "AAAA"
    with pytest.raises(SignatureError) as excinfo:
        verify_envelope(envelope, public_key_of(generate_key()))
    assert excinfo.value.code == ERR_UNSUPPORTED


def test_spki_sha256_deterministic_and_pem_roundtrip():
    public_key = public_key_of(generate_key())
    digest = spki_sha256_hex(public_key)
    assert len(digest) == 64
    reloaded = load_public_key_from_pem(public_key_to_pem(public_key))
    assert spki_sha256_hex(reloaded) == digest


def test_private_key_pem_roundtrip():
    private_key = generate_key()
    pem = private_key_to_pem(private_key)
    loaded = serialization.load_pem_private_key(pem, password=None)
    assert spki_sha256_hex(loaded.public_key()) == spki_sha256_hex(
        private_key.public_key()
    )


def test_signature_is_raw_64_bytes_base64url():
    # Ed25519 raw signature is 64 bytes → 86 base64url chars (no padding).
    import base64

    envelope = _sign(make_origin_envelope(), generate_key())
    raw = base64.urlsafe_b64decode(envelope["sig"] + "==")
    assert len(raw) == 64