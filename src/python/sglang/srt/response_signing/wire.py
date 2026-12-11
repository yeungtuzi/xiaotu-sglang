"""Wire-level parsing + encoding helpers.

Covers the parsing rules of docs/protocol.md §3 item 6 and the header encoding
of §2.2:

* ``parse_json_strict`` — decode UTF-8 and parse JSON while **rejecting duplicate
  keys** and invalid UTF-8 / lone surrogates. The protocol requires its own
  parser rather than a language-default deserializer (a default parser silently
  collapses duplicate keys, which is a signature-evasion surface).
* base64url without padding — the ``X-LLM-Signature`` header carrier (§2.2).

Pure stdlib; importable standalone in offline tests.
"""

from __future__ import annotations

import base64
import json


def _reject_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate object key: {key!r}")
        obj[key] = value
    return obj


def parse_json_strict(raw):
    """Parse ``raw`` (UTF-8 JSON) rejecting duplicate keys / invalid UTF-8.

    Raises ``ValueError`` on invalid UTF-8, duplicate keys, or malformed JSON.
    """
    if not isinstance(raw, (bytes, bytearray)):
        raise TypeError("parse_json_strict expects bytes")
    try:
        text = bytes(raw).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid UTF-8: {exc}") from exc
    # Python's UTF-8 decoder already rejects lone surrogates (invalid UTF-8).
    try:
        return json.loads(text, object_pairs_hook=_reject_duplicates)
    except ValueError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc


def b64url_encode(data: bytes) -> str:
    """base64url-encode ``data`` without padding (§2.2 header form)."""
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def b64url_decode(text: str) -> bytes:
    """Decode a base64url string (padding optional on input)."""
    if not isinstance(text, str):
        raise TypeError("b64url_decode expects str")
    padded = text + "=" * (-len(text) % 4)
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        raise ValueError(f"invalid base64url: {exc}") from exc