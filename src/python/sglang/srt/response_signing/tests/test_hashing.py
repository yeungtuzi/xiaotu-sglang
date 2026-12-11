import hashlib

import pytest

from hashing import HASH_PREFIX, is_hash_string, sha256_hex


def test_sha256_hex_format():
    # Known vector: SHA-256 of the empty input.
    empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert sha256_hex(b"") == HASH_PREFIX + empty
    assert is_hash_string(sha256_hex(b""))


def test_sha256_hex_abc():
    # Known vector: SHA-256 of "abc".
    abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert sha256_hex(b"abc") == HASH_PREFIX + abc


def test_is_hash_string():
    assert is_hash_string(sha256_hex(b"x"))
    assert not is_hash_string("sha256:XYZ")
    assert not is_hash_string("md5:abc")
    assert not is_hash_string("sha256:" + "a" * 63)  # too short
    assert not is_hash_string("sha256:" + "A" * 64)  # uppercase hex rejected
    assert not is_hash_string(None)