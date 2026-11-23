#!/bin/bash
# 把上游 DSv4.1 代码应用到 fork（覆盖前做 .bak_qfnmx_ds41 备份）
set -uo pipefail
FORK=/h/sgl-musa-0516/python
TAR=/h/ds41_port.tgz
STAMP=$(date +%Y%m%d_%H%M%S)
cd "$FORK"
mkdir -p /h/ds41_backup
tar tzf "$TAR" | while read -r p; do
  case "$p" in */) continue;; esac
  if [ -f "$FORK/$p" ]; then
    mkdir -p "/h/ds41_backup/$STAMP/$(dirname "$p")"
    cp -a "$FORK/$p" "/h/ds41_backup/$STAMP/$p"
  fi
done
tar xzf "$TAR" -C "$FORK"
echo "applied; backup at /h/ds41_backup/$STAMP"
find "$FORK/sglang" -name "*.py" -newer "$TAR" 2>/dev/null | wc -l
