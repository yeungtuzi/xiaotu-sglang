#!/usr/bin/env python3
"""Reassemble model weights that were split into <=90 MiB parts for git.

Each big file (e.g. models/control_50k/bf16/mtp.safetensors) is stored as
mtp.safetensors.part-00, .part-01, ... because GitHub rejects files >100 MiB.
This script concatenates the parts and verifies the sha256 recorded in
MANIFEST.json (which always hashes the *original* file, not the parts).
"""

import hashlib
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PART_RE = re.compile(r"^(?P<base>.+)\.part-\d+$")


def sha256(path: str, buf: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(buf), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    manifest = json.load(open(os.path.join(ROOT, "MANIFEST.json"), encoding="utf-8"))
    expected = {}
    for sec in manifest["sections"].values():
        for entry in sec["files"]:
            if entry.get("sha256"):
                expected[entry["path"]] = entry["sha256"]

    bases = {}
    for dirpath, _dirnames, filenames in os.walk(os.path.join(ROOT, "models")):
        for name in filenames:
            m = PART_RE.match(name)
            if m:
                bases.setdefault(os.path.join(dirpath, m.group("base")), []).append(name)

    rc = 0
    for base, names in sorted(bases.items()):
        rel = os.path.relpath(base, ROOT)
        parts = sorted(names, key=lambda n: int(n.rsplit("-", 1)[1]))
        if os.path.exists(base):
            print(f"[skip] {rel}: original already present")
        else:
            with open(base, "wb") as out:
                for name in parts:
                    with open(os.path.join(os.path.dirname(base), name), "rb") as f:
                        while True:
                            chunk = f.read(1 << 20)
                            if not chunk:
                                break
                            out.write(chunk)
            print(f"[join] {rel} <- {len(parts)} parts")
        if rel in expected:
            got = sha256(base)
            if got != expected[rel]:
                print(f"[FAIL] {rel}: sha256 {got} != {expected[rel]}")
                rc = 1
            else:
                print(f"[ok]   {rel}: sha256 matches MANIFEST.json")
        else:
            print(f"[warn] {rel}: no sha256 in MANIFEST.json")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
