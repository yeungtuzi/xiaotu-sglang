#!/bin/bash
# Isolated MUSA SDK 5.2.2 + conda sglang-py310 + aarch64 glibc math-vector shim
# for running/building xiaotu-sglang M1000 (mp_22) kernels without modifying
# vendor /home/lf/sglang-m1000 or system /usr/local/musa.

_M1000_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export XIAOTU_SGLANG_ROOT="${XIAOTU_SGLANG_ROOT:-$(cd "$_M1000_SCRIPT_DIR/../.." && pwd)}"

if [ -f /home/lf/sglang-m1000/env.sh ]; then
    source /home/lf/sglang-m1000/env.sh
else
    echo "[env_m1000] WARNING: /home/lf/sglang-m1000/env.sh not found" >&2
fi

export QFNMX_SO_DIR="${QFNMX_SO_DIR:-$XIAOTU_SGLANG_ROOT/build_musa_mp_22_so}"
export M1000_OFFLOAD_ARCH="${M1000_OFFLOAD_ARCH:-mp_22}"
export MUSA_SHIM_DIR="${MUSA_SHIM_DIR:-/opt/musa-shim}"
