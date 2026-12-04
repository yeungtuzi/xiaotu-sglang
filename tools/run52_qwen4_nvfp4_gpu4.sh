#!/usr/bin/env bash
set -eo pipefail
ulimit -c 0 2>/dev/null || true

export MUSA_HOME=/opt/musa52/musa
export PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
export PYTHONPATH=/opt/py52:/h/sgl-qwen4-s5000/python

export TORCHDYNAMO_DISABLE=1
export QFNMX_SO_DIR="${QFNMX_SO_DIR:-/h/musa52_qwen4_so}"
export QFNMX_MOE_KERNEL=0
export QFNMX_PLE_OFFLOAD=1
export QFNMX_PLE_HOST_GATHER=1
export QFNMX_MUSA_POOL="${QFNMX_MUSA_POOL:-0}"
export MUSA_GRAPH_ARENA="${MUSA_GRAPH_ARENA:-1}"
export MUSA_GRAPH_ALLOC="${MUSA_GRAPH_ALLOC:-1}"
export XTS_NVFP4_GEMV_MAX_M="${XTS_NVFP4_GEMV_MAX_M:-16}"

MODEL_PATH="${MODEL_PATH:-/data/models/Qwen/Qwen4-35B-A3B-NVFP4}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_PATH}/tokenizer-compat}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-31040}"
LOG_FILE="${QWEN4_LOG:-/h/probe/qwen4_nvfp4_gpu4.log}"

mkdir -p "$(dirname "$LOG_FILE")"
cd /h

exec python3.10 -u -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --tokenizer-path "${TOKENIZER_PATH}" \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --trust-remote-code \
  --language-only \
  --tp-size 1 \
  --dtype bfloat16 \
  --host "${HOST}" \
  --port "${PORT}" \
  --mem-fraction-static "${MEM_FRAC:-0.85}" \
  --page-size 64 \
  --disable-radix-cache \
  --chunked-prefill-size 8192 \
  --max-running-requests 32 \
  --cuda-graph-backend-decode full \
  --cuda-graph-bs-decode 1 2 4 8 16 \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  "$@" > "${LOG_FILE}" 2>&1
