#!/usr/bin/env bash
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/csrc" && pwd)"
OUT_SO="${1:-/h/sglang-qsa/python/sglang/srt/layers/moe/_mp31_fp8_block_gemm.so}"

export MUSA_HOME="${MUSA_HOME:-/opt/musa52/musa}"
export PATH="$MUSA_HOME/bin:/opt/musa52/bin:$PATH"

mkdir -p "$(dirname "$OUT_SO")"
"$MUSA_HOME/bin/mcc" -O3 -std=c++17 -shared -fPIC --offload-arch=mp_31 \
  -I"$SRC_DIR" \
  -I/opt/sglk/third_party/mutlass/include \
  -I/opt/sglk/third_party/mutlass/tools/util/include \
  "$SRC_DIR/mp31_fp8_block_gemm.mu" \
  -L"$MUSA_HOME/lib" \
  -Wl,-rpath,"$MUSA_HOME/lib" \
  -Wl,--no-as-needed -lmusart -lmusa \
  -o "$OUT_SO"

ls -lh "$OUT_SO"
nm -D "$OUT_SO" | grep mp31_fp8_block_gemm || true
