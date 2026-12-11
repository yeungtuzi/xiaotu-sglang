import pytest

from wire import b64url_decode, b64url_encode, parse_json_strict


def test_parse_json_strict_valid():
    assert parse_json_strict(b'{"a":1,"b":[1,2]}') == {"a": 1, "b": [1, 2]}


def test_parse_json_strict_rejects_duplicate_keys():
    # §3 item 6: duplicate keys must be rejected, not silently collapsed.
    with pytest.raises(ValueError, match="duplicate"):
        parse_json_strict(b'{"a":1,"a":2}')


def test_parse_json_strict_rejects_duplicate_keys_nested():
    with pytest.raises(ValueError, match="duplicate"):
        parse_json_strict(b'{"outer":{"k":1,"k":2}}')


def test_parse_json_strict_rejects_invalid_utf8():
    with pytest.raises(ValueError):
        parse_json_strict(b'{"a":"\xff\xfe"}')


def test_parse_json_strict_rejects_malformed():
    with pytest.raises(ValueError):
        parse_json_strict(b'{"a":1,}')
    with pytest.raises(ValueError):
        parse_json_strict(b"not json")


def test_b64url_roundtrip():
    for data in [b"", b"hello", bytes(range(256)), b"\xfb\xff\xfe"]:
        enc = b64url_encode(data)
        assert "=" not in enc  # no padding (§2.2)
        assert b64url_decode(enc) == data


def test_b64url_decode_tolerates_padding():
    assert b64url_decode(b64url_encode(b"abc") + "==") == b"abc"


def test_b64url_decode_invalid():
    with pytest.raises(ValueError):
        b64url_decode("not*base64!!")