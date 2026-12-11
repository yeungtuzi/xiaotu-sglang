import hashlib
from datetime import datetime, timezone

import pytest

from errors import (
    ERR_DEPLOYMENT_MISMATCH,
    ERR_DEPLOYMENT_UNKNOWN,
    ERR_UNKNOWN_KEY,
    SignatureError,
)
from registry import (
    DeploymentRecord,
    Registry,
    SigningKey,
    manifest_sha256,
    registry_from_dict,
)
from signing import generate_key, public_key_of, public_key_to_pem, spki_sha256_hex


def _key(key_id="k1", alg="ed25519", valid_until="2030-01-01T00:00:00Z"):
    public_key = public_key_of(generate_key())
    return SigningKey(
        key_id=key_id,
        alg=alg,
        spki_sha256=spki_sha256_hex(public_key),
        valid_until=valid_until,
        spki_pem=public_key_to_pem(public_key),
    )


def _registry(*records):
    return Registry(list(records))


def test_lookup_key_found():
    key = _key()
    registry = _registry(
        DeploymentRecord(deployment_id="d1", role="origin", signing_keys=[key])
    )
    found = registry.lookup_key("d1", "k1", role="origin", alg="ed25519")
    assert found is key


def test_lookup_unknown_deployment():
    registry = _registry()
    with pytest.raises(SignatureError) as excinfo:
        registry.lookup_key("nope", "k1")
    assert excinfo.value.code == ERR_DEPLOYMENT_UNKNOWN


def test_lookup_unknown_key():
    registry = _registry(
        DeploymentRecord(
            deployment_id="d1", role="origin", signing_keys=[_key(key_id="k1")]
        )
    )
    with pytest.raises(SignatureError) as excinfo:
        registry.lookup_key("d1", "other")
    assert excinfo.value.code == ERR_UNKNOWN_KEY


def test_lookup_role_mismatch():
    registry = _registry(
        DeploymentRecord(
            deployment_id="d1", role="origin", signing_keys=[_key(key_id="k1")]
        )
    )
    with pytest.raises(SignatureError) as excinfo:
        registry.lookup_key("d1", "k1", role="relay")
    assert excinfo.value.code == ERR_DEPLOYMENT_MISMATCH


def test_lookup_alg_mismatch():
    registry = _registry(
        DeploymentRecord(
            deployment_id="d1", role="origin", signing_keys=[_key(key_id="k1")]
        )
    )
    with pytest.raises(SignatureError) as excinfo:
        registry.lookup_key("d1", "k1", alg="ES256")
    assert excinfo.value.code == ERR_DEPLOYMENT_MISMATCH


def test_lookup_expired_key():
    registry = _registry(
        DeploymentRecord(
            deployment_id="d1",
            role="origin",
            signing_keys=[_key(key_id="k1", valid_until="2000-01-01T00:00:00Z")],
        )
    )
    now = datetime(2026, 12, 5, tzinfo=timezone.utc)
    with pytest.raises(SignatureError) as excinfo:
        registry.lookup_key("d1", "k1", now=now)
    assert excinfo.value.code == ERR_DEPLOYMENT_MISMATCH


def test_key_lookup_is_per_deployment_not_global():
    # G24: a key_id bound to d1 must NOT resolve under d2.
    registry = _registry(
        DeploymentRecord(deployment_id="d1", role="origin", signing_keys=[_key("k1")]),
        DeploymentRecord(deployment_id="d2", role="origin", signing_keys=[]),
    )
    with pytest.raises(SignatureError) as excinfo:
        registry.lookup_key("d2", "k1")
    assert excinfo.value.code == ERR_UNKNOWN_KEY


def test_check_key_pin_match():
    _registry().check_key_pin(_key())  # must not raise


def test_check_key_pin_mismatch():
    key = _key()
    key.spki_sha256 = "0" * 64  # wrong pin
    with pytest.raises(SignatureError) as excinfo:
        _registry().check_key_pin(key)
    assert excinfo.value.code == ERR_DEPLOYMENT_MISMATCH


def test_check_key_pin_missing_material():
    key = _key()
    key.spki_pem = None
    with pytest.raises(SignatureError):
        _registry().check_key_pin(key)


def test_get_public_key_roundtrip():
    key = _key()
    public_key = _registry().get_public_key(key)
    assert spki_sha256_hex(public_key) == key.spki_sha256


def test_manifest_sha256_encoding_and_sorting():
    # Two files; sorted by UTF-8 bytes of path → a.txt before b.txt.
    digest = manifest_sha256(
        [("b.txt", "b" * 64, 10), ("a.txt", "a" * 64, 20)]
    )
    # Each entry is "path\0sha256\0size\n"; sorted by UTF-8 bytes of path.
    # (Built without an f-string so "\0" is never followed by a digit → no
    # accidental octal escape.)
    entry_a = "a.txt" + "\0" + ("a" * 64) + "\0" + "20" + "\n"
    entry_b = "b.txt" + "\0" + ("b" * 64) + "\0" + "10" + "\n"
    expected = hashlib.sha256((entry_a + entry_b).encode("utf-8")).hexdigest()
    assert digest == expected


def test_manifest_sha256_normalizes_paths():
    # Leading "./" and backslashes are normalized; result is path-form independent.
    assert manifest_sha256([("./a.txt", "a" * 64, 1)]) == manifest_sha256(
        [("a.txt", "a" * 64, 1)]
    )
    assert manifest_sha256([("dir\\a.txt", "a" * 64, 1)]) == manifest_sha256(
        [("dir/a.txt", "a" * 64, 1)]
    )


def test_registry_from_dict():
    doc = {
        "version": 1,
        "deployments": [
            {
                "deployment_id": "d1",
                "role": "origin",
                "model": "qwen3-0.6b",
                "signs_every_response": True,
                "signing_keys": [
                    {
                        "key_id": "k1",
                        "alg": "ed25519",
                        "spki_sha256": "a" * 64,
                        "valid_until": "2030-01-01T00:00:00Z",
                    }
                ],
            }
        ],
    }
    registry = registry_from_dict(doc)
    record = registry.get_deployment("d1")
    assert record.role == "origin"
    assert record.signs_every_response is True
    assert registry.lookup_key("d1", "k1").alg == "ed25519"