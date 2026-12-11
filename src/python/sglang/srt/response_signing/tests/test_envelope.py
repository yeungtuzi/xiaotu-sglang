import pytest

from errors import (
    ERR_CHILD_HASH_MISSING,
    ERR_INVALID_ENVELOPE,
    ERR_ORIGIN_MISSING,
    ERR_UNKNOWN_FIELD,
    ERR_UNSUPPORTED,
    SignatureError,
)
from envelope import (
    build_sign_input,
    canonical_envelope_bytes,
    decode_header,
    encode_header,
    envelope_sign_input_bytes,
    parse_parent,
    validate_envelope,
)
from helpers import make_origin_envelope, make_relay_envelope


def test_validate_origin_ok():
    envelope = make_origin_envelope()
    assert validate_envelope(envelope) is envelope


def test_validate_relay_ok():
    parent = canonical_envelope_bytes(make_origin_envelope()).decode("utf-8")
    envelope = make_relay_envelope(parent)
    assert validate_envelope(envelope) is envelope


def test_unknown_field_rejected():
    envelope = make_origin_envelope()
    envelope["evil"] = 1
    with pytest.raises(SignatureError) as excinfo:
        validate_envelope(envelope)
    assert excinfo.value.code == ERR_UNKNOWN_FIELD


def test_origin_with_parent_rejected():
    envelope = make_origin_envelope(parent="{}")
    with pytest.raises(SignatureError) as excinfo:
        validate_envelope(envelope)
    assert excinfo.value.code == ERR_ORIGIN_MISSING


def test_origin_with_child_hash_rejected():
    envelope = make_origin_envelope(child_hash="sha256:" + "0" * 64)
    with pytest.raises(SignatureError) as excinfo:
        validate_envelope(envelope)
    assert excinfo.value.code == ERR_INVALID_ENVELOPE


def test_relay_missing_parent_rejected():
    envelope = make_relay_envelope("{}")
    del envelope["parent"]
    with pytest.raises(SignatureError) as excinfo:
        validate_envelope(envelope)
    assert excinfo.value.code == ERR_INVALID_ENVELOPE


def test_relay_missing_child_hash_rejected():
    envelope = make_relay_envelope("{}")
    del envelope["child_hash"]
    with pytest.raises(SignatureError) as excinfo:
        validate_envelope(envelope)
    assert excinfo.value.code == ERR_CHILD_HASH_MISSING


def test_parent_must_be_canonical_string_not_object():
    # §4: parent must be a canonicalized string, not a nested object.
    envelope = make_relay_envelope("{}")
    envelope["parent"] = {"v": 1}
    with pytest.raises(SignatureError) as excinfo:
        validate_envelope(envelope)
    assert excinfo.value.code == ERR_INVALID_ENVELOPE


def test_bad_nonce_rejected():
    envelope = make_origin_envelope(nonce="NOT-HEX")
    with pytest.raises(SignatureError):
        validate_envelope(envelope)


def test_bad_hash_rejected():
    envelope = make_origin_envelope(response_hash="sha256:XYZ")
    with pytest.raises(SignatureError):
        validate_envelope(envelope)


def test_unsupported_alg_rejected():
    # This build's whitelist is {ed25519}; ES256 is a future extension point.
    envelope = make_origin_envelope(alg="ES256")
    with pytest.raises(SignatureError) as excinfo:
        validate_envelope(envelope)
    assert excinfo.value.code == ERR_UNSUPPORTED


def test_unsupported_version_rejected():
    envelope = make_origin_envelope(v=2)
    with pytest.raises(SignatureError) as excinfo:
        validate_envelope(envelope)
    assert excinfo.value.code == ERR_UNSUPPORTED


def test_missing_required_field_rejected():
    envelope = make_origin_envelope()
    del envelope["request_hash"]
    with pytest.raises(SignatureError) as excinfo:
        validate_envelope(envelope)
    assert excinfo.value.code == ERR_INVALID_ENVELOPE


def test_build_sign_input_excludes_sig_and_unknown():
    envelope = make_origin_envelope()
    envelope["sig"] = "AAAA"
    sign_input = build_sign_input(envelope)
    assert "sig" not in sign_input
    assert sign_input["request_hash"] == envelope["request_hash"]
    assert sign_input["role"] == "origin"


def test_relay_sign_input_includes_parent_and_child_hash():
    parent = canonical_envelope_bytes(make_origin_envelope()).decode("utf-8")
    envelope = make_relay_envelope(parent)
    sign_input = build_sign_input(envelope)
    assert sign_input["parent"] == parent
    assert sign_input["child_hash"] == envelope["child_hash"]
    assert sign_input["requested_model"] == "qwen3-0.6b-alias"


def test_sign_input_bytes_deterministic():
    envelope = make_origin_envelope()
    assert envelope_sign_input_bytes(envelope) == envelope_sign_input_bytes(dict(envelope))


def test_header_roundtrip():
    envelope = make_origin_envelope()
    envelope["sig"] = "MEUCIQdemo"
    header = encode_header(envelope)
    assert "=" not in header  # no padding (§2.2)
    assert decode_header(header) == envelope


def test_parse_parent_roundtrip():
    upstream = make_origin_envelope()
    parent = canonical_envelope_bytes(upstream).decode("utf-8")
    assert parse_parent(parent) == upstream


def test_parse_parent_rejects_duplicate_keys():
    with pytest.raises(SignatureError):
        parse_parent('{"v":1,"v":2}')