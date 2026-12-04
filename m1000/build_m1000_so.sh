#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env_m1000.sh"

exec bash "$XIAOTU_SGLANG_ROOT/tools/build_musa_so.sh"
