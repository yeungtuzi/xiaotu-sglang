"""Offline vectors for the RFC 8785 canonicalizer (docs/protocol.md §3, P6).

These are the shared foundation vectors: both the Python signer and the DSH
(TypeScript) verifier must agree on them. They cover structure, string escaping,
UTF-16 key ordering (including the non-BMP case P6 calls out), integer
serialization, and -0 normalisation.
"""

import json

import pytest

from canonical import canonicalize, canonicalize_bytes


def test_empty_containers():
    assert canonicalize({}) == "{}"
    assert canonicalize([]) == "[]"


def test_scalars():
    assert canonicalize(None) == "null"
    assert canonicalize(True) == "true"
    assert canonicalize(False) == "false"
    assert canonicalize(0) == "0"
    assert canonicalize(-1) == "-1"


def test_object_keys_sorted_ascii():
    assert canonicalize({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_nested_and_array_order_preserved():
    obj = {"a": [3, 1, 2], "b": {"z": 0, "y": 0}}
    assert canonicalize(obj) == '{"a":[3,1,2],"b":{"y":0,"z":0}}'


def test_string_escaping():
    # tab, newline, quote, backslash, and a control char (< 0x20 -> \uXXXX lower).
    obj = {"a": "tab\tnl\nq\"b\\s\u0001"}
    assert canonicalize(obj) == '{"a":"tab\\tnl\\nq\\"b\\\\s\\u0001"}'


def test_non_ascii_emitted_as_raw_utf8():
    assert canonicalize("café") == '"café"'
    assert canonicalize_bytes("café") == '"café"'.encode("utf-8")


def test_utf16_key_order_non_bmp():
    # RFC 8785 orders keys by UTF-16 code units, NOT code points.
    # U+FFFD is one code unit (0xFFFD); U+1F600 is a surrogate pair
    # (0xD83D 0xDE00). Code-point order would put U+FFFD first; UTF-16 order
    # puts U+1F600 (0xD83D) first. This is the P6 non-BMP boundary case.
    obj = {"\uFFFD": 1, "\U0001F600": 2}
    assert canonicalize(obj) == '{"\U0001F600":2,"\uFFFD":1}'


def test_integer_serialization():
    obj = {"v": 1, "issued_at": 1764891234}
    assert canonicalize(obj) == '{"issued_at":1764891234,"v":1}'


def test_negative_zero_normalises():
    assert canonicalize(-0.0) == "0"
    assert canonicalize({"n": -0.0}) == '{"n":0}'


def test_simple_floats_shortest_roundtrip():
    # Floats are outside the protocol's signed domain, but common values must be
    # stable + shortest-round-trip for generality.
    assert canonicalize(0.5) == "0.5"
    assert canonicalize(1.5) == "1.5"
    assert canonicalize(3.14) == "3.14"
    assert canonicalize(2.0) == "2"  # integral float -> integer form


def test_nan_inf_rejected():
    with pytest.raises(ValueError):
        canonicalize(float("nan"))
    with pytest.raises(ValueError):
        canonicalize(float("inf"))


def test_unsupported_type_rejected():
    with pytest.raises(TypeError):
        canonicalize({"a": {1, 2, 3}})  # sets are not JSON


def test_roundtrip_stability():
    obj = {
        "z": 1,
        "a": {"q": [1, 2, {"b": "x", "a": "y"}], "p": None},
        "m": "héllo\u00e9",
    }
    first = canonicalize(obj)
    # Re-parsing the canonical form must reproduce it byte-for-byte.
    assert canonicalize(json.loads(first)) == first
    assert canonicalize_bytes(obj) == first.encode("utf-8")


def test_protocol_sign_input_shape():
    # A signature-input-shaped object (all strings/ints, as the real envelope is):
    # canonical form must be deterministic and free of floats.
    sign_input = {
        "v": 1,
        "alg": "ed25519",
        "key_id": "origin-qwen3-01",
        "role": "origin",
        "deployment_id": "qwen3-06b-cpu-01",
        "model": "qwen3-0.6b",
        "client_digest": "sha256:5f1c",
        "request_hash": "sha256:aa11",
        "nonce": "b3f1c2d4",
        "response_hash": "sha256:8a3d",
        "issued_at": 1764891234,
        "sig": "MEUCIQdummy",
    }
    out = canonicalize(sign_input)
    assert out.startswith('{"alg":"ed25519"')
    assert '"issued_at":1764891234' in out
    assert '"v":1' in out
    # Deterministic across calls.
    assert canonicalize(sign_input) == out