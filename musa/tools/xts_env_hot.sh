#!/bin/bash
# Toggle the GPU hot-expert pool (and per-op timing) in the runtime env file.
#
# IMPORTANT: /h/probe/xts_env keys are the *raw* names the engine looks up
# (`HOT_EXPERTS_TABLE`), NOT the `XTS_`-prefixed shell variables — `_env()`
# checks the hot file first and only then looks at `os.environ["XTS_" + name]`.
# Getting this backwards (the first milestone-1 attempt) silently changes nothing.
#
# Usage:  bash /h/probe/xts_env_hot.sh on [slots]   # default 640 slots (16/layer)
#         bash /h/probe/xts_env_hot.sh off
set -u
ENVF=/h/probe/xts_env
MODE=${1:-off}
SLOTS=${2:-640}

[ -f "$ENVF" ] || { echo "missing $ENVF"; exit 1; }
cp -f "$ENVF" "${ENVF}.bak_hot"

set_kv() {  # set_kv KEY VALUE  (replace the line if present, else append)
  local k=$1 v=$2
  if grep -qE "^${k}=" "$ENVF"; then
    sed -i "s|^${k}=.*|${k}=${v}|" "$ENVF"
  else
    printf '%s=%s\n' "$k" "$v" >> "$ENVF"
  fi
}

if [ "$MODE" = "on" ]; then
  set_kv HOT_EXPERTS_TABLE /h/probe/ds41f_16.tup
  set_kv HOT_EXPERTS_BUDGET "$SLOTS"
  set_kv HOT_EXPERTS_MIN_PER_LAYER 1
  set_kv HOT_EXPERTS_ACTIVE 1
  set_kv HOT_EXPERTS_PER_LAYER 16      # uniform fallback when the table is absent
  set_kv HOT_EXPERTS_MAX_GPU "3:10"    # per-step cap: T=1 vs T>1
  set_kv HOT_EXPERTS_WINDOW 64
  set_kv OP_TIMING 1
else
  set_kv HOT_EXPERTS_TABLE ""
  set_kv HOT_EXPERTS_ACTIVE 0
  set_kv HOT_EXPERTS_PER_LAYER 0
  set_kv OP_TIMING 0
fi

echo "--- ${ENVF} (hot-expert keys) ---"
grep -E "^(HOT_EXPERTS_|OP_TIMING)" "$ENVF"
