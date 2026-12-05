#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_m1000.sh"

export PYTHONPATH="${XIAOTU_OVERLAY_DIR:-/home/lf/xiaotu-sglang-overlay}${PYTHONPATH:+:$PYTHONPATH}"
export XIAOTU_SKIP_VISION="${XIAOTU_SKIP_VISION:-1}"
export XIAOTU_SKIP_MTP="${XIAOTU_SKIP_MTP:-1}"
export XIAOTU_PLE_DIR="${XIAOTU_PLE_DIR:-/home/lf/models/Qwen4-35B-A3B-NVFP4}"
export SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB="${SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB:-0.5}"

MODEL_PATH="${MODEL_PATH:-/home/lf/models/Qwen4-35B-A3B-NVFP4}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_PATH}/tokenizer-compat}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-31020}"

export XIAOTU_EXPERT_PAGING="${XIAOTU_EXPERT_PAGING:-1}"
export XIAOTU_EXPERT_PACK_DIR="${XIAOTU_EXPERT_PACK_DIR:-${MODEL_PATH}-extents}"
if [ "${XIAOTU_EXPERT_PAGING}" = "1" ] && [ ! -f "${XIAOTU_EXPERT_PACK_DIR}/manifest.json" ]; then
  echo "[launch_qwen4_nvfp4] WARN: ${XIAOTU_EXPERT_PACK_DIR}/manifest.json not found; falling back to XIAOTU_EXPERT_PAGING=0" >&2
  export XIAOTU_EXPERT_PAGING=0
fi

if [ "${XIAOTU_EXPERT_PAGING}" = "1" ]; then
  export XIAOTU_EXPERT_SLOTS="${XIAOTU_EXPERT_SLOTS:-64}"
  export XIAOTU_EXPERT_PREFETCH="${XIAOTU_EXPERT_PREFETCH:-1}"
  CONTEXT_LENGTH="${CONTEXT_LENGTH:-32768}"
  MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-32768}"
else
  CONTEXT_LENGTH="${CONTEXT_LENGTH:-4096}"
  MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-8192}"
fi

exec python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --tokenizer-path "${TOKENIZER_PATH}" \
  --dtype bfloat16 \
  --tp 1 \
  --language-model-only \
  --disable-cuda-graph \
  --trust-remote-code \
  --ple-offload-embedding \
  --ple-offload-backend safetensors \
  --ple-offload-dir "${XIAOTU_PLE_DIR}" \
  --page-size 16 \
  --mem-fraction-static 0.90 \
  --context-length "${CONTEXT_LENGTH}" \
  --max-running-requests 4 \
  --max-mamba-cache-size 8 \
  --max-total-tokens "${MAX_TOTAL_TOKENS}" \
  --model-loader-extra-config '{"enable_multithread_load": false}' \
  --weight-loader-drop-cache-after-load \
  --host "${HOST}" \
  --port "${PORT}" \
  "$@"
