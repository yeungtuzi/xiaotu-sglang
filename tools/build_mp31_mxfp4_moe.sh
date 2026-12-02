#!/bin/bash
set -euo pipefail
MUSA_HOME="${MUSA_HOME:-/opt/musa52/musa}"
OUT="${1:-/h/sglang-qsa/python/sglang/srt/layers/moe/_mp31_mxfp4_moe.so}"
SRC="${2:-/h/probe/mp31_mxfp4_moe.mu}"

echo "[build] compiling $SRC -> $OUT"
"$MUSA_HOME/bin/mcc" -O3 -std=c++17 -fPIC -shared \
  --offload-arch=mp_31 \
  "$SRC" \
  -L"$MUSA_HOME/lib" -Wl,-rpath,"$MUSA_HOME/lib" -Wl,--no-as-needed -lmusart -lmusa \
  -o "$OUT"
ls -lh "$OUT"
nm -D "$OUT" | grep mp31_mxfp4_moe_forward
