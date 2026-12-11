"""Trust store / registry (§8): deployment → signing-key bindings.

Implements the out-of-band key binding of §8 / G24 / ADR-013: each deployment
record binds ``key_id -> (alg, SPKI, valid_until)`` to a ``deployment_id``; key
lookup is by ``(deployment_id, key_id)`` (never global), the envelope ``role``
must match the record, and the SPKI is pinned by ``spki_sha256``. There is no
online resolution and no trust-on-first-use.

Also provides the ``manifest_sha256`` computation of §8 (weights manifest).
"""

from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone

try:  # in-package import
    from .errors import (
        ERR_DEPLOYMENT_MISMATCH,
        ERR_DEPLOYMENT_UNKNOWN,
        ERR_UNKNOWN_KEY,
        SignatureError,
    )
    from .signing import load_public_key_from_pem, spki_sha256_hex
except ImportError:  # standalone (tests put the module dir on sys.path)
    from errors import (
        ERR_DEPLOYMENT_MISMATCH,
        ERR_DEPLOYMENT_UNKNOWN,
        ERR_UNKNOWN_KEY,
        SignatureError,
    )
    from signing import load_public_key_from_pem, spki_sha256_hex


@dataclass
class SigningKey:
    key_id: str
    alg: str
    spki_sha256: str  # pin: sha256 hex of the SPKI DER (§8)
    valid_until: str  # ISO 8601, e.g. "2027-03-05T00:00:00Z"
    spki_pem: bytes | None = None  # provisioned public key material (out-of-band)


@dataclass
class DeploymentRecord:
    deployment_id: str
    role: str  # "origin" | "relay"
    model: str | None = None
    signing_keys: list = field(default_factory=list)
    signs_every_response: bool = False  # §16 signing-policy declaration
    expected_hop_count: int | None = None  # §16 strip detection (optional)
    weights: dict | None = None  # informational (§8 / §14)
    engine: dict | None = None  # informational (§8)
    upstreams_allowed: list | None = None  # §14 strict fallback whitelist


def _parse_iso(ts: str) -> datetime:
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _is_expired(valid_until: str, now: datetime) -> bool:
    try:
        expiry = _parse_iso(valid_until)
    except ValueError:
        return True  # an unparseable expiry fails closed
    return now >= expiry


class Registry:
    """An out-of-band trust store of deployment records (§8)."""

    def __init__(self, deployments=None):
        self._deployments = {}
        for record in deployments or []:
            self.add_deployment(record)

    def add_deployment(self, record: DeploymentRecord) -> None:
        self._deployments[record.deployment_id] = record

    def get_deployment(self, deployment_id: str):
        return self._deployments.get(deployment_id)

    def deployment_ids(self):
        return list(self._deployments)

    def lookup_key(
        self,
        deployment_id: str,
        key_id: str,
        *,
        role: str | None = None,
        alg: str | None = None,
        now: datetime | None = None,
    ) -> SigningKey:
        """Resolve ``(deployment_id, key_id)`` → ``SigningKey``, enforcing §8.

        Raises ``SignatureError`` (``deployment_unknown`` / ``unknown_key_i`` /
        ``deployment_mismatch``) on any binding violation.
        """
        record = self._deployments.get(deployment_id)
        if record is None:
            raise SignatureError(
                ERR_DEPLOYMENT_UNKNOWN,
                f"deployment_id {deployment_id!r} not in registry",
                deployment_id=deployment_id,
            )
        if role is not None and record.role != role:
            raise SignatureError(
                ERR_DEPLOYMENT_MISMATCH,
                f"role mismatch for {deployment_id!r}: envelope {role!r} "
                f"vs registry {record.role!r}",
                deployment_id=deployment_id,
            )
        for key in record.signing_keys:
            if key.key_id != key_id:
                continue
            if alg is not None and key.alg != alg:
                raise SignatureError(
                    ERR_DEPLOYMENT_MISMATCH,
                    f"alg mismatch for key {key_id!r}: envelope {alg!r} "
                    f"vs registry {key.alg!r}",
                    key_id=key_id,
                )
            if now is not None and _is_expired(key.valid_until, now):
                raise SignatureError(
                    ERR_DEPLOYMENT_MISMATCH,
                    f"key {key_id!r} expired (valid_until {key.valid_until!r})",
                    key_id=key_id,
                )
            return key
        raise SignatureError(
            ERR_UNKNOWN_KEY,
            f"key_id {key_id!r} not bound to deployment {deployment_id!r}",
            deployment_id=deployment_id,
            key_id=key_id,
        )

    def check_key_pin(self, key: SigningKey) -> None:
        """Verify the provisioned SPKI matches the out-of-band pin (§8 / G24)."""
        if key.spki_pem is None:
            raise SignatureError(
                ERR_DEPLOYMENT_MISMATCH,
                f"key {key.key_id!r} has no provisioned SPKI material",
                key_id=key.key_id,
            )
        public_key = load_public_key_from_pem(key.spki_pem)
        actual = spki_sha256_hex(public_key)
        if actual != key.spki_sha256:
            raise SignatureError(
                ERR_DEPLOYMENT_MISMATCH,
                f"SPKI pin mismatch for key {key.key_id!r}",
                key_id=key.key_id,
            )

    def get_public_key(self, key: SigningKey):
        """Load the provisioned SPKI public key for ``key`` (pin-checked)."""
        self.check_key_pin(key)
        return load_public_key_from_pem(key.spki_pem)


def registry_from_dict(doc: dict) -> Registry:
    """Build a ``Registry`` from a §8 registry document (JSON-decoded).

    ``spki_pem`` is not part of the §8 document (the SPKI is provisioned
    out-of-band); records loaded this way carry pins only and need their PEM
    material attached before verification.
    """
    deployments = []
    for dep in doc.get("deployments", []):
        keys = [
            SigningKey(
                key_id=k["key_id"],
                alg=k["alg"],
                spki_sha256=k["spki_sha256"],
                valid_until=k["valid_until"],
                spki_pem=k.get("spki_pem"),
            )
            for k in dep.get("signing_keys", [])
        ]
        deployments.append(
            DeploymentRecord(
                deployment_id=dep["deployment_id"],
                role=dep["role"],
                model=dep.get("model"),
                signing_keys=keys,
                signs_every_response=dep.get("signs_every_response", False),
                expected_hop_count=dep.get("expected_hop_count"),
                weights=dep.get("weights"),
                engine=dep.get("engine"),
                upstreams_allowed=dep.get("upstreams_allowed"),
            )
        )
    return Registry(deployments)


def manifest_sha256(files) -> str:
    """Compute the weights ``manifest_sha256`` per §8.

    ``files`` is an iterable of ``(path, sha256_hex, size_bytes)``. Each entry is
    encoded as ``path\\0sha256\\0size\\n``; the concatenation — sorted by the UTF-8
    bytes of ``path`` — is SHA-256'd. Paths are NFC-normalized, use ``/``
    separators, and carry no leading ``./`` (§8).
    """
    entries = []
    for path, digest, size in files:
        normalized = unicodedata.normalize("NFC", path).replace("\\", "/")
        while normalized.startswith("./"):
            normalized = normalized[2:]
        entries.append((normalized, digest, int(size)))
    # Sort by UTF-8 bytes of path (§8: not locale collation).
    entries.sort(key=lambda entry: entry[0].encode("utf-8"))
    blob = b"".join(
        f"{path}\0{digest}\0{size}\n".encode("utf-8")
        for path, digest, size in entries
    )
    return hashlib.sha256(blob).hexdigest()