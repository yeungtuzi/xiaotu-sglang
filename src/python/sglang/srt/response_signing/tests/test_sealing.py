import gzip

import pytest

from hashing import sha256_hex
from sealing import (
    LLM_SIGNATURE_MEMBER,
    decode_content_encoding,
    response_hash,
    set_top_level_member,
    strip_top_level_member,
)

# A compact OpenAI-style chat completion body (no signature yet).
CONTENT = (
    b'{"id":"chatcmpl-1","object":"chat.completion","model":"qwen3-0.6b",'
    b'"choices":[{"message":{"role":"assistant","content":"hi"}}],'
    b'"usage":{"prompt_tokens":5,"completion_tokens":1}}'
)
ENV_VALUE = b'{"v":1,"alg":"ed25519","key_id":"k1","role":"relay","sig":"abc"}'


def test_response_hash_without_signature_is_plain_sha256():
    assert response_hash(CONTENT) == sha256_hex(CONTENT)


def test_set_then_strip_recovers_content_byte_for_byte():
    with_sig = set_top_level_member(CONTENT, LLM_SIGNATURE_MEMBER, ENV_VALUE)
    assert strip_top_level_member(with_sig) == CONTENT


def test_strip_first_member():
    body = b'{"llm_signature":{"v":1},"a":1}'
    assert strip_top_level_member(body) == b'{"a":1}'


def test_strip_only_member_yields_empty_object():
    body = b'{"llm_signature":{"v":1}}'
    assert strip_top_level_member(body) == b"{}"


def test_strip_middle_member_preserves_order():
    body = b'{"a":1,"llm_signature":{"v":1},"b":2}'
    assert strip_top_level_member(body) == b'{"a":1,"b":2}'


def test_response_hash_ignores_signature_bytes():
    with_sig = set_top_level_member(CONTENT, LLM_SIGNATURE_MEMBER, ENV_VALUE)
    # Stripping the signature must leave the content hash unchanged (§5.2bis).
    assert response_hash(with_sig) == response_hash(CONTENT) == sha256_hex(CONTENT)


def test_replacing_signature_keeps_content_hash():
    first = set_top_level_member(CONTENT, LLM_SIGNATURE_MEMBER, ENV_VALUE)
    second = set_top_level_member(first, LLM_SIGNATURE_MEMBER, b'{"v":1,"sig":"zzz"}')
    assert strip_top_level_member(second) == CONTENT
    assert response_hash(second) == sha256_hex(CONTENT)


def test_tampering_content_changes_hash():
    with_sig = set_top_level_member(CONTENT, LLM_SIGNATURE_MEMBER, ENV_VALUE)
    tampered = with_sig.replace(b'"content":"hi"', b'"content":"hi!"')
    assert response_hash(tampered) != sha256_hex(CONTENT)


def test_set_on_empty_object():
    out = set_top_level_member(b"{}", LLM_SIGNATURE_MEMBER, ENV_VALUE)
    assert out == b'{"llm_signature":' + ENV_VALUE + b"}"
    assert strip_top_level_member(out) == b"{}"


def test_content_encoding_gzip():
    compressed = gzip.compress(CONTENT)
    assert decode_content_encoding(compressed, "gzip") == CONTENT
    assert response_hash(compressed, "gzip") == sha256_hex(CONTENT)


def test_content_encoding_identity_and_none():
    assert decode_content_encoding(CONTENT, None) == CONTENT
    assert decode_content_encoding(CONTENT, "identity") == CONTENT


def test_content_encoding_unsupported_rejected():
    from errors import SignatureError

    with pytest.raises(SignatureError):
        decode_content_encoding(b"x", "br")


def test_strip_non_object_top_level_rejected():
    from errors import SignatureError

    with pytest.raises(SignatureError):
        strip_top_level_member(b"[1,2,3]")


def test_strip_required_missing_raises():
    from errors import SignatureError

    with pytest.raises(SignatureError):
        strip_top_level_member(CONTENT, required=True)