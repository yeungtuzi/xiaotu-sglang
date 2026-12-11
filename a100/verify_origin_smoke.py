#!/usr/bin/env python3
"""Independent smoke verifier for the trusted-llm-service ORIGIN (single hop).

Reads only artifacts off disk:
  * the request body bytes the client sent       (--request)
  * the response body bytes received             (--response)
  * the X-LLM-Signature header value             (--headers, a raw HTTP header dump)
  * the nonce the client sent                    (--nonce)
  * the deployment PUBLIC key (SPKI PEM)         (--public-key)

It deliberately never imports sglang, litellm or sglang's serving stack: it uses
only the pure `response_signing` port layer plus the public key, which is what a
third party would have. That is the point of the protocol — verification must not
depend on the code that produced the response.

Checks (protocol v0.6):
  1. envelope parses and passes structural validation;
  2. response_hash seals the exact wire bytes (llm_signature stripped only);
  3. client_digest equals sha256 of the request bytes the origin received;
  4. nonce equals the nonce the client sent (replay binding);
  5. Ed25519 signature verifies over the canonical sign_input;
  6. a one-byte body edit is detected (negative control).

Usage:
  python verify_origin_smoke.py \
      --request sig_req.json --response sig_body.json \
      --headers sig_headers.txt --nonce "$NONCE" \
      --public-key ~/lvllm/gateway/signing/origin_ed25519.pub.pem
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys

# Allow running straight from the sglang source tree (flat import of the port
# layer) without installing it: response_signing uses in-package/fallback imports.
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RS = os.path.join(_HERE, "sglang", "python", "sglang", "srt", "response_signing")
if os.path.isdir(_RS):
    sys.path.insert(0, _RS)

import envelope as env  # noqa: E402
import sealing  # noqa: E402
import signing  # noqa: E402

SIGNATURE_HEADER = "x-llm-signature"


def read_header(headers_path: str) -> str:
    with open(headers_path, "rb") as fh:
        raw = fh.read()
    for line in raw.split(b"\r\n"):
        name, _, value = line.partition(b":")
        if name.strip().lower() == SIGNATURE_HEADER.encode():
            # HTTP header values are ASCII in this protocol (base64url + JSON).
            return value.strip().decode("ascii")
    raise SystemExit(f"verify: no {SIGNATURE_HEADER} header in {headers_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", required=True)
    ap.add_argument("--response", required=True)
    ap.add_argument("--headers", required=True)
    ap.add_argument("--nonce", required=True)
    ap.add_argument("--public-key", required=True)
    args = ap.parse_args()

    with open(args.request, "rb") as fh:
        req_body = fh.read()
    with open(args.response, "rb") as fh:
        resp_body = fh.read()
    with open(args.public_key, "rb") as fh:
        pub_pem = fh.read()

    envelope = env.decode_header(read_header(args.headers))
    failures: list[str] = []

    def check(label: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}{(' -- ' + detail) if detail else ''}")
        if not ok:
            failures.append(label)

    print("envelope:")
    for key in ("v", "alg", "key_id", "role", "deployment_id", "model"):
        print(f"  {key}: {envelope.get(key)}")

    # 1. structural validation
    try:
        env.validate_envelope(envelope, require_sig=True)
        check("structural validation", True)
    except Exception as exc:  # noqa: BLE001
        check("structural validation", False, repr(exc))

    # 2. byte-level seal over the exact wire bytes
    h_wire = sealing.response_hash(resp_body)
    check("response_hash seals wire bytes", envelope.get("response_hash") == h_wire,
          f"{envelope.get('response_hash')}")

    # 3. request binding
    h_req = "sha256:" + hashlib.sha256(req_body).hexdigest()
    check("client_digest == sha256(request bytes)",
          envelope.get("client_digest") == h_req, h_req)

    # 4. nonce echo / replay binding
    check("nonce == client-sent nonce", envelope.get("nonce") == args.nonce,
          args.nonce)

    # 5. signature
    pub = signing.load_public_key_from_pem(pub_pem)
    ok = signing.verify_envelope(envelope, pub)
    check("Ed25519 signature", ok)
    check("key_id binds to public key",
          envelope.get("key_id") == signing.spki_sha256_hex(pub)[:16],
          signing.spki_sha256_hex(pub)[:16])

    # 6. negative control: a single edited byte must break the seal
    if b"Hello!" in resp_body:
        tampered = resp_body.replace(b"Hello!", b"Hallo!", 1)
    else:
        tampered = resp_body[:-2] + b"X}"
    check("tampered body detected", sealing.response_hash(tampered) != envelope.get("response_hash"))

    print(f"\n{'PASS' if not failures else 'FAIL'} ({len(failures)} failed check(s))")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
