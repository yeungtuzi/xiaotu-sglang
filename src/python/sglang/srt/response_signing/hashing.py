"""SHA-256 helpers + the wire hash-string format (docs/protocol.md §5).

Every hash field on the wire uses the format ``sha256:<64 lowercase hex>``
(§2.2 envelope examples, §5). These helpers are pure (stdlib only) so they can
be imported standalone in offline tests.
"""

from __future__ import annotations

import hashlib
import re

HASH_PREFIX = "sha256:"
_HEX64_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def sha256_hex(data: bytes) -> str:
    """Return ``sha256:<64 lowercase hex>`` for ``data``."""
    return HASH_PREFIX + hashlib.sha256(data).hexdigest()


def is_hash_string(value: str) -> bool:
    """True if ``value`` is a well-formed ``sha256:<64 hex>`` hash string."""
    return isinstance(value, str) and bool(_HEX64_RE.match(value))