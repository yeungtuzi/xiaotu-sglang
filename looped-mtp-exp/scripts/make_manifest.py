#!/usr/bin/env python3
"""Generate MANIFEST.json for the looped-mtp-exp directory.

Walks data/, models/, docs/, code/ and records relative path, byte size and sha256.
Intended to make the experiment assets reconstructible/verifiable after any copy.
"""

import hashlib
import json
import os
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECTIONS = ("docs", "code", "data", "models")
IGNORE_NAMES = {"__pycache__", ".DS_Store"}
IGNORE_SUFFIX = {".pyc"}


def sha256(path: str, buf: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(buf)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "root": ROOT,
        "sections": {},
        "totals": {"files": 0, "bytes": 0},
    }
    for section in SECTIONS:
        base = os.path.join(ROOT, section)
        if not os.path.isdir(base):
            continue
        entries = []
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in IGNORE_NAMES]
            for name in sorted(filenames):
                if os.path.splitext(name)[1] in IGNORE_SUFFIX or ".part-" in name:
                    continue
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, ROOT)
                if not os.path.exists(full):
                    # broken symlink (e.g. tokenizer files linked into /data/models on the origin host)
                    entries.append({"path": rel, "bytes": None, "sha256": None,
                                    "broken_symlink": os.readlink(full)})
                    continue
                entries.append(
                    {"path": rel, "bytes": os.path.getsize(full), "sha256": sha256(full)}
                )
        sec_bytes = sum(e["bytes"] for e in entries)
        manifest["sections"][section] = {
            "file_count": len(entries),
            "bytes": sec_bytes,
            "files": entries,
        }
        manifest["totals"]["files"] += len(entries)
        manifest["totals"]["bytes"] += sec_bytes

    out = os.path.join(ROOT, "MANIFEST.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"wrote {out}")
    for name, sec in manifest["sections"].items():
        print(f"  {name:8s} files={sec['file_count']:4d} bytes={sec['bytes']:,}")
    print(f"  totals   files={manifest['totals']['files']} bytes={manifest['totals']['bytes']:,}")


if __name__ == "__main__":
    main()
