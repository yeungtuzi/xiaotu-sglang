"""Generate ``protocol_vectors.json`` — the shared interop test corpus.

Both the Python reference verifier (this repo) and the TypeScript DSH-plugin
verifier (M2) must reproduce these byte-for-byte; that is the interoperability
contract referenced by the IETF draft.

Design notes:
* **Canonicalization** vectors carry hand-derived RFC 8785 / JCS expectations
  (ground truth), and the generator asserts the reference implementation
  matches them before writing — so a vector is never "whatever the impl did".
  The ``p6_nonbmp_utf16_order`` case is the discriminator that catches a naive
  code-point sort (a supplementary-plane char must sort before a BMP CJK char
  under UTF-16 code-unit ordering, the opposite of code-point ordering).
* **Hash** vectors use ``hashlib``/``gzip`` directly (independent of the impl).
* **Signature** vectors use fixed 32-byte seeds. Ed25519 signatures are
  deterministic, so a (seed, message, signature) triple is valid across
  implementations; ``sign_input_hex`` lets the TS side check canonicalization.

Run: ``python gen_vectors.py`` (writes ``protocol_vectors.json`` beside it).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.dirname(HERE)
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

from canonical import canonicalize  # noqa: E402
from envelope import build_sign_input  # noqa: E402
from hashing import sha256_hex  # noqa: E402
from sealing import response_hash  # noqa: E402
from signing import (  # noqa: E402
    Ed25519PrivateKey,
    public_key_of,
    public_key_to_pem,
    sign_envelope,
    verify_envelope,
)

PROTOCOL = "trusted-llm-service"
VERSION = "0.7"
NONCE = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6"
ISSUED_AT = 1764891234


def seed_key(seed_byte: int) -> Ed25519PrivateKey:
    return Ed25519PrivateKey.from_private_bytes(bytes([seed_byte]) * 32)


def seed_hex(seed_byte: int) -> str:
    return (bytes([seed_byte]) * 32).hex()


# --- canonicalization (hand-derived JCS ground truth) ------------------------

# P6 discriminator code points (built via chr() to avoid literal-char ambiguity):
#   _P6_SUPP = U+10000, a supplementary char whose first UTF-16 unit is 0xD800
#   _P6_BMP  = U+E000, the first BMP code point above the surrogate range
_P6_SUPP = chr(0x10000)
_P6_BMP = chr(0xE000)

CANONICAL_CASES = [
    ("key_order_basic", "object keys sorted lexicographically",
     {"b": 1, "a": 2}, '{"a":2,"b":1}'),
    ("negative_zero", "-0 normalises to 0",
     {"a": -0.0}, '{"a":0}'),
    ("integers", "integers serialize without decimals",
     {"n": 42, "m": -7}, '{"m":-7,"n":42}'),
    ("string_quote_escape", "double quote escaped as \\\"",
     {"a": 'x"y'}, '{"a":"x\\"y"}'),
    ("control_char_escape", "control char as lowercase \\u00XX",
     {"a": "x\u0001y"}, '{"a":"x\\u0001y"}'),
    ("nested", "nested objects/arrays canonicalized recursively",
     {"b": [1, {"z": 0, "a": True}], "a": None},
     '{"a":null,"b":[1,{"a":true,"z":0}]}'),
    ("empty_containers", "empty object/array preserved",
     {"a": {}, "b": []}, '{"a":{},"b":[]}'),
    ("unicode_value_raw_utf8", "non-ASCII emitted as raw UTF-8, not \\u",
     {"a": "café"}, '{"a":"café"}'),
    ("array_order_preserved", "array element order is NOT sorted",
     [3, 1, 2], "[3,1,2]"),
    ("top_level_string", "bare string at top level",
     "hello", '"hello"'),
    ("max_safe_integer", "2^53-1 boundary serializes exactly",
     {"n": 2**53 - 1}, '{"n":9007199254740991}'),
    # P6 discriminator: UTF-16 code-unit ordering vs code-point ordering.
    # "𐀀" (U+10000) begins with high surrogate 0xD800 (55296); U+E000 is the
    # first BMP code point above the surrogate range (0xE000 = 57344). UTF-16
    # compares first units 0xD800 < 0xE000, so "𐀀" sorts FIRST. A code-point
    # sort compares 0x10000 > 0xE000 and puts U+E000 first — the opposite.
    # (Everyday BMP chars like CJK/Hangul sit BELOW 0xD800, so they cannot
    # discriminate; the boundary char must be in 0xDC00..0xFFFF.)
    ("p6_nonbmp_utf16_order",
     "UTF-16 code-unit key ordering: supplementary char sorts before U+E000",
     {_P6_BMP: 2, _P6_SUPP: 1},
     '{"' + _P6_SUPP + '":1,"' + _P6_BMP + '":2}'),

]


def build_canonical_vectors():
    vectors = []
    for vid, description, value, expected in CANONICAL_CASES:
        got = canonicalize(value)
        assert got == expected, (
            f"canonical self-check failed for {vid!r}: {got!r} != {expected!r}"
        )
        vectors.append({
            "id": vid,
            "description": description,
            "input": value,
            "expected": expected,
        })
    return vectors


# --- hashing ------------------------------------------------------------------

def build_hash_vectors():
    vectors = []

    plain = b'{"model":"qwen3-0.6b","choices":[]}'
    vectors.append({
        "id": "sha256_hex_basic",
        "description": "sha256_hex prefixes the digest with sha256:",
        "body_hex": b"hello world".hex(),
        "encoding": None,
        "expected": "sha256:" + hashlib.sha256(b"hello world").hexdigest(),
    })
    vectors.append({
        "id": "response_hash_no_signature",
        "description": "response_hash of a body without llm_signature is sha256(body)",
        "body_hex": plain.hex(),
        "encoding": None,
        "expected": "sha256:" + hashlib.sha256(plain).hexdigest(),
    })

    gz = gzip.compress(plain)
    vectors.append({
        "id": "response_hash_gzip",
        "description": "response_hash decompresses gzip before hashing",
        "body_hex": gz.hex(),
        "encoding": "gzip",
        "expected": "sha256:" + hashlib.sha256(plain).hexdigest(),
    })

    # --- jcs (content anchor) vectors — v0.7 / ADR-020 -----------------------
    # jcs mode strips the top-level llm_signature, parses the remainder, and
    # digests its RFC 8785 canonical form. Canonicalization correctness is
    # pinned separately by the canonical vectors; here we pin the strip+parse+
    # digest composition. Expected values are derived with hashlib over
    # canonicalize(parsed_content), independent of response_hash.

    # (a) strip is exercised: the body carries a top-level llm_signature that
    #     must NOT contribute to the digest.
    jcs_content = b'{"id":"chatcmpl-1","object":"chat.completion","msg":"Hello!"}'
    jcs_body = (
        b'{"id":"chatcmpl-1","object":"chat.completion","llm_signature":"SIG",'
        b'"msg":"Hello!"}'
    )
    vectors.append({
        "id": "response_hash_jcs_strips_signature",
        "description": "jcs hash = sha256(JCS(parsed body minus top-level llm_signature))",
        "body_hex": jcs_body.hex(),
        "encoding": None,
        "hash_mode": "jcs",
        "expected": "sha256:" + hashlib.sha256(
            canonicalize(json.loads(jcs_content)).encode("utf-8")
        ).hexdigest(),
    })

    # (b) content anchor: two bodies with the same content but different byte
    #     order (and a signature member) produce the SAME jcs digest.
    jcs_reorder_a = b'{"a":1,"b":2,"llm_signature":"SIG"}'
    jcs_reorder_b = b'{"b":2,"a":1,"llm_signature":"SIG"}'
    jcs_reorder_expected = "sha256:" + hashlib.sha256(
        canonicalize({"a": 1, "b": 2}).encode("utf-8")
    ).hexdigest()
    vectors.append({
        "id": "response_hash_jcs_reorder_stable",
        "description": "jcs digest is stable across top-level key reordering (content anchor)",
        "body_hex": jcs_reorder_a.hex(),
        "encoding": None,
        "hash_mode": "jcs",
        "expected": jcs_reorder_expected,
    })
    vectors.append({
        "id": "response_hash_jcs_reorder_stable_b",
        "description": "same content, reordered bytes → identical jcs digest (pair with _reorder_stable)",
        "body_hex": jcs_reorder_b.hex(),
        "encoding": None,
        "hash_mode": "jcs",
        "expected": jcs_reorder_expected,
    })

    # (c) bytes mode is NOT reorder-stable (the v0.6 contrast, pinned so a
    #     regression cannot silently make bytes mode behave like jcs). Uses a
    #     signature-free body so the digest is purely byte-exact.
    bytes_reorder_body = b'{"b":2,"a":1}'
    vectors.append({
        "id": "response_hash_bytes_reorder_differs",
        "description": "bytes hash is byte-exact: differs from its key-reordered twin {\"a\":1,\"b\":2}",
        "body_hex": bytes_reorder_body.hex(),
        "encoding": None,
        "hash_mode": "bytes",
        "expected": "sha256:" + hashlib.sha256(bytes_reorder_body).hexdigest(),
    })

    # Cross-check against the implementation before emitting.
    for vector in vectors:
        body = bytes.fromhex(vector["body_hex"])
        if vector["id"] == "sha256_hex_basic":
            got = sha256_hex(body)
        else:
            got = response_hash(
                body, vector["encoding"], hash_mode=vector.get("hash_mode", "bytes")
            )
        assert got == vector["expected"], f"hash self-check failed: {vector['id']}"
    return vectors


# --- signing ------------------------------------------------------------------

def _origin_envelope(key_id: str, deployment_id: str):
    return {
        "v": 1,
        "alg": "ed25519",
        "key_id": key_id,
        "role": "origin",
        "deployment_id": deployment_id,
        "model": "qwen3-0.6b",
        "client_digest": sha256_hex(b"the-request-body"),
        "request_hash": sha256_hex(b"the-request-body"),
        "nonce": NONCE,
        "response_hash": sha256_hex(b"the-response-body"),
        "issued_at": ISSUED_AT,
    }


def _relay_envelope(key_id: str, deployment_id: str, parent_envelope: dict):
    envelope = _origin_envelope(key_id, deployment_id)
    envelope["role"] = "relay"
    envelope["child_hash"] = sha256_hex(b"the-response-body")
    envelope["parent"] = canonicalize(parent_envelope)
    return envelope


def build_signature_vectors():
    vectors = []
    negative = []

    # Origin: sign + verify.
    origin_key = seed_key(1)
    origin_pub = public_key_of(origin_key)
    origin_env = _origin_envelope("origin-key-01", "origin-a100")
    origin_sig = sign_envelope(origin_env, origin_key)
    origin_sign_input = canonicalize(build_sign_input(origin_env)).encode("utf-8")
    assert verify_envelope({**origin_env, "sig": origin_sig}, origin_pub)
    vectors.append({
        "id": "ed25519_origin",
        "algorithm": "ed25519",
        "private_key_seed_hex": seed_hex(1),
        "public_key_pem": public_key_to_pem(origin_pub).decode("ascii"),
        "envelope": origin_env,
        "sign_input_hex": origin_sign_input.hex(),
        "expected_sig_b64url": origin_sig,
    })

    # Relay: signs over a parent envelope (exercises the parent/child_hash fields).
    relay_key = seed_key(2)
    relay_pub = public_key_of(relay_key)
    upstream = _origin_envelope("upstream-key-01", "upstream-a100")
    relay_env = _relay_envelope("relay-key-01", "relay-a100-litellm", upstream)
    relay_sig = sign_envelope(relay_env, relay_key)
    relay_sign_input = canonicalize(build_sign_input(relay_env)).encode("utf-8")
    assert verify_envelope({**relay_env, "sig": relay_sig}, relay_pub)
    vectors.append({
        "id": "ed25519_relay",
        "algorithm": "ed25519",
        "private_key_seed_hex": seed_hex(2),
        "public_key_pem": public_key_to_pem(relay_pub).decode("ascii"),
        "envelope": relay_env,
        "sign_input_hex": relay_sign_input.hex(),
        "expected_sig_b64url": relay_sig,
    })

    # Origin declaring hash_mode="jcs" (v0.7): hash_mode is inside the §4
    # sign-input, so this vector pins that a TS verifier must include it.
    jcs_key = seed_key(4)
    jcs_pub = public_key_of(jcs_key)
    jcs_body = b'{"id":"chatcmpl-1","object":"chat.completion","msg":"Hello!"}'
    jcs_env = _origin_envelope("origin-key-jcs-01", "origin-a100-jcs")
    jcs_env["hash_mode"] = "jcs"
    jcs_env["response_hash"] = "sha256:" + hashlib.sha256(
        canonicalize(json.loads(jcs_body)).encode("utf-8")
    ).hexdigest()
    jcs_sig = sign_envelope(jcs_env, jcs_key)
    jcs_sign_input = canonicalize(build_sign_input(jcs_env)).encode("utf-8")
    assert verify_envelope({**jcs_env, "sig": jcs_sig}, jcs_pub)
    vectors.append({
        "id": "ed25519_origin_jcs_hash_mode",
        "algorithm": "ed25519",
        "private_key_seed_hex": seed_hex(4),
        "public_key_pem": public_key_to_pem(jcs_pub).decode("ascii"),
        "envelope": jcs_env,
        "sign_input_hex": jcs_sign_input.hex(),
        "expected_sig_b64url": jcs_sig,
    })

    # Negative: a signature over a DIFFERENT message must not verify this envelope.
    wrong_key = seed_key(3)
    tampered_env = dict(origin_env)
    tampered_env["issued_at"] = ISSUED_AT + 1  # different sign_input
    wrong_sig = sign_envelope(tampered_env, origin_key)
    assert not verify_envelope({**origin_env, "sig": wrong_sig}, origin_pub)
    negative.append({
        "id": "ed25519_rejects_foreign_signature",
        "algorithm": "ed25519",
        "public_key_pem": public_key_to_pem(origin_pub).decode("ascii"),
        "envelope": origin_env,
        "wrong_sig_b64url": wrong_sig,
    })

    return vectors, negative


def main():
    canonical = build_canonical_vectors()
    hashing = build_hash_vectors()
    signature, signature_negative = build_signature_vectors()

    doc = {
        "protocol": PROTOCOL,
        "version": VERSION,
        "description": (
            "Interop vectors for the trusted-llm-service wire protocol. The "
            "Python reference verifier and the TypeScript DSH-plugin verifier "
            "must reproduce every value byte-for-byte."
        ),
        "canonical": canonical,
        "hash": hashing,
        "signature": signature,
        "signature_negative": signature_negative,
    }
    out_path = os.path.join(HERE, "protocol_vectors.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(
        f"wrote {out_path}: {len(canonical)} canonical, {len(hashing)} hash, "
        f"{len(signature)} signature (+{len(signature_negative)} negative)"
    )


if __name__ == "__main__":
    main()