#!/usr/bin/env bash
# 由 index.html 的静态打印层（?static=1）生成 PDF。
# 依赖：playwright 自带的无头 Chromium，或环境变量 CHROME_BIN 指定的二进制。
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=build; mkdir -p "$OUT"

B="${CHROME_BIN:-}"
if [ -z "$B" ]; then
  for c in /root/.cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell \
           /root/.cache/ms-playwright/chromium-*/chrome-linux/chrome; do
    [ -x "$c" ] && B="$c" && break
  done
fi
[ -n "$B" ] || { echo "找不到无头 Chromium，请设置 CHROME_BIN"; exit 2; }

"$B" --headless --no-sandbox --disable-gpu --force-device-scale-factor=1 \
     --no-pdf-header-footer --virtual-time-budget=6000 \
     --print-to-pdf="$PWD/$OUT/report.pdf" \
     "file://$PWD/index.html?static=1" 2>/dev/null || true

python3 - <<'PY'
import os, subprocess
f = 'build/report.pdf'
info = subprocess.run(['pdfinfo', f], capture_output=True, text=True).stdout
pages = next((l.split(':')[1].strip() for l in info.splitlines() if l.startswith('Pages')), '?')
print('%s · %s 页 · %.1f MiB' % (f, pages, os.path.getsize(f) / 1048576.0))
PY
