#!/bin/bash
# 撤销 DSv4.1 移植：恢复备份 + 删除新增文件
set -uo pipefail
FORK=/h/sgl-musa-0516/python
for B in /h/ds41_backup/*/; do
  [ -d "$B" ] || continue
  ( cd "$B" && find . -type f | while read -r p; do cp -a "$B/$p" "$FORK/$p"; done )
  echo "restored from $B"
done
# 删除本次新增（不在原始 fork 文件清单里的）
python3 - <<'PY'
import json, os
FORK="/h/sgl-musa-0516/python"
orig=set(l.strip() for l in open("/h/fork_files_orig.txt"))
removed=0
for man in ["/h/ds41_manifest_final.json"]:
    if not os.path.exists(man): continue
    d=json.load(open(man))
    for rel in d.get("add", []):
        p=os.path.join(FORK, rel)
        if os.path.exists(p) and rel not in orig:
            os.remove(p); removed+=1
print("removed", removed)
PY
