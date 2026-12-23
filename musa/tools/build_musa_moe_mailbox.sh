#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MUSA_HOME="${MUSA_HOME:-/opt/musa52/musa}"
MCC="${MCC:-${MUSA_HOME}/bin/mcc}"
MUSA_ARCH="${MUSA_ARCH:-mp_31}"
OUT_DIR="${OUT_DIR:-${QFNMX_SO_DIR:-${SCRIPT_DIR}}}"
SRC="${SCRIPT_DIR}/csrc/musa_moe_mailbox.mu"
OUT_SO="${OUT_DIR}/libmusa_moe_mailbox.so"

mkdir -p "${OUT_DIR}"
"${MCC}" -O3 -std=c++17 -fPIC -shared "--offload-arch=${MUSA_ARCH}" \
  -I"${MUSA_HOME}/include" -L"${MUSA_HOME}/lib" \
  "${SRC}" -lpthread -o "${OUT_SO}"

ls -lh "${OUT_SO}"
