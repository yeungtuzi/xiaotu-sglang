#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env_m1000.sh"

BUILD_SCRIPT="$XIAOTU_SGLANG_ROOT/musa/tools/build_musa_so.sh"
if [ ! -f "$BUILD_SCRIPT" ]; then
    BUILD_SCRIPT="$XIAOTU_SGLANG_ROOT/tools/build_musa_so.sh"
fi
exec bash "$BUILD_SCRIPT"
