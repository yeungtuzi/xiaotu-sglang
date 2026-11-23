#!/bin/bash
set -uo pipefail
FORK=/h/sgl-musa-0516/python
B1=/h/ds41_backup/20261124_065241
B2=/h/ds41_backup/20261124_065323
for B in "$B1" "$B2"; do
  [ -d "$B" ] || continue
  ( cd "$B" && find . -type f | sed 's|^\./||' | while read -r p; do cp -a "$B/$p" "$FORK/$p"; done )
  echo "restored $B"
done
python3 - <<'PY'
import json, os
FORK="/h/sgl-musa-0516/python"
orig=set(l.strip() for l in open("/h/fork_files_orig.txt"))
man=json.load(open("/h/ds41_manifest_final.json"))
n=0; left=[]
for rel in man["add"]:
    p=os.path.join(FORK, rel)
    if os.path.exists(p) and rel not in orig:
        os.remove(p); n+=1
for rel in (man["add"]+man["overwrite"]):
    if os.path.exists(os.path.join(FORK, rel)) and rel not in orig:
        left.append(rel)
print("removed", n, "leftover-new", len(left))
for f in left[:10]: print("  left:", f)
PY
