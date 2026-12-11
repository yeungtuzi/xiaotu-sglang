#!/bin/bash
# Manage 8 independent TP=1 Qwen/Qwen3.8-27B-FP8 SGLang extraction servers on MTT S5000 (GPUs 0..7)
# Supports: prewarm | start | stop | status (and LAUNCH_COUNT=1 / BASE_PORT=31100 for single-GPU test)

set -euo pipefail

CMD=${1:-start}
LAUNCH_COUNT=${LAUNCH_COUNT:-8}
START_GPU=${START_GPU:-0}
BASE_PORT=${BASE_PORT:-31100}
MEM_FRACTION=${MEM_FRACTION:-0.82}
CUDA_GRAPH_MAX_BS_DECODE=${CUDA_GRAPH_MAX_BS_DECODE:-64}
MAX_RUNNING_REQUESTS=${MAX_RUNNING_REQUESTS:-64}
CHUNKED_PREFILL_SIZE=${CHUNKED_PREFILL_SIZE:-32768}
MAX_PREFILL_TOKENS=${MAX_PREFILL_TOKENS:-16384}
LOG_DIR=${LOG_DIR:-/d/qwen38_27b_pr/logs}
HS_BIN_DIR=${HS_BIN_DIR:-/dev/shm/qwen38_hs_bin}
MODEL_PATH=${MODEL_PATH:-/data/models/Qwen/Qwen3.8-27B-FP8}

mkdir -p "${LOG_DIR}" "${HS_BIN_DIR}"

_prewarm() {
  echo "[prewarm] Reading ${MODEL_PATH} weights into Linux page cache..."
  local t0
  t0=$(date +%s)
  cat "${MODEL_PATH}"/*.safetensors > /dev/null
  echo "[prewarm] Done in $(( $(date +%s) - t0 ))s"
}

_stop() {
  echo "[stop] Stopping extraction SGLang servers..."
  for i in $(seq 0 7); do
    local pidfile="${LOG_DIR}/extract_gpu${i}.pid"
    if [ -f "${pidfile}" ]; then
      local pid
      pid=$(cat "${pidfile}" || true)
      if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
        kill "${pid}" 2>/dev/null || true
      fi
      rm -f "${pidfile}"
    fi
  done
  sleep 2
  pkill -9 -f "sglang.launch_server" 2>/dev/null || true
  pkill -9 -f "sglang::" 2>/dev/null || true
  rm -rf "${HS_BIN_DIR:?}/"* /d/qwen38_27b_pr/tmp_hs_bin/* 2>/dev/null || true
  sleep 2
  echo "[stop] Cleanup done."
}

_start() {
  # Verify free /dev/shm >= 16 GB, else fallback to /d/qwen38_27b_pr/tmp_hs_bin
  local avail_kb
  avail_kb=$(df -Pk /dev/shm | awk 'NR==2 {print $4}')
  if [ "${avail_kb:-0}" -lt 16777216 ]; then
    HS_BIN_DIR="/d/qwen38_27b_pr/tmp_hs_bin"
    mkdir -p "${HS_BIN_DIR}"
  fi
  echo "[start] Using HS_BIN_DIR=${HS_BIN_DIR} (LAUNCH_COUNT=${LAUNCH_COUNT}, MAX_RUNNING=${MAX_RUNNING_REQUESTS})"
  _prewarm

  export MUSA_HOME=/opt/musa52/musa
  export PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin
  export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
  export PYTHONPATH=/opt/py52:/h/sgl-musa-0516/python
  export TORCHDYNAMO_DISABLE=1
  export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
  export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
  export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
  export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-4}
  export TORCH_NUM_THREADS=${TORCH_NUM_THREADS:-4}
  export QFNMX_SO_DIR=/h/musa52_so
  export QFNMX_FP8_GEMV=1
  export QFNMX_FP8_GEMV_MAXM=2
  export QFNMX_BF16_GEMV=1
  export QFNMX_BF16_GEMV_MINK=1024
  export QFNMX_BF16_GEMV_MAXN=1024
  export QFNMX_BF16_GEMV_MAXM=2
  export QFNMX_BF16_SWIGLU=1
  export QFNMX_BF16_SWIGLU_MAXM=5
  export QFNMX_GDN_WARPS=8
  export QFNMX_MUSA_POOL=0
  export MUSA_GRAPH_ARENA=1
  export MUSA_GRAPH_ALLOC=1

  for k in $(seq 0 $((LAUNCH_COUNT - 1))); do
    local gpu=$((START_GPU + k))
    local port=$((BASE_PORT + k))
    local hs_sub="${HS_BIN_DIR}/gpu${gpu}"
    mkdir -p "${hs_sub}"
    local logfile="${LOG_DIR}/extract_gpu${gpu}.log"
    local pidfile="${LOG_DIR}/extract_gpu${gpu}.pid"
    (
      export MUSA_VISIBLE_DEVICES="${gpu}"
      export QFNMX_HS_BIN_DIR="${hs_sub}"
      export TMPDIR="/tmp/sgl_extract_gpu${gpu}"
      mkdir -p "${TMPDIR}"
      cd /h
      exec python3.10 -u -m sglang.launch_server \
        --model-path "${MODEL_PATH}" \
        --trust-remote-code \
        --tp-size 1 \
        --host 127.0.0.1 \
        --port "${port}" \
        --mm-attention-backend sdpa \
        --mem-fraction-static "${MEM_FRACTION}" \
        --page-size 64 \
        --disable-radix-cache \
        --mamba-radix-cache-strategy extra_buffer \
        --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}" \
        --max-prefill-tokens "${MAX_PREFILL_TOKENS}" \
        --cuda-graph-backend-decode full \
        --cuda-graph-max-bs-decode "${CUDA_GRAPH_MAX_BS_DECODE}" \
        --max-running-requests "${MAX_RUNNING_REQUESTS}" \
        --decode-log-interval 10 \
        --enable-return-hidden-states \
        > "${logfile}" 2>&1
    ) &
    echo $! > "${pidfile}"
    echo "[start] Launched GPU ${gpu} on port ${port} (pid $(cat "${pidfile}"))"
  done

  echo "[wait] Waiting for ${LAUNCH_COUNT} server(s) to pass /health..."
  local t0
  t0=$(date +%s)
  for k in $(seq 0 $((LAUNCH_COUNT - 1))); do
    local gpu=$((START_GPU + k))
    local port=$((BASE_PORT + k))
    local ready=0
    for _ in $(seq 1 180); do
      if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
        ready=1
        break
      fi
      local pid
      pid=$(cat "${LOG_DIR}/extract_gpu${gpu}.pid" 2>/dev/null || true)
      if [ -n "${pid}" ] && ! kill -0 "${pid}" 2>/dev/null; then
        echo "[ERROR] GPU ${gpu} server exited early! Tail of ${LOG_DIR}/extract_gpu${gpu}.log:"
        tail -n 30 "${LOG_DIR}/extract_gpu${gpu}.log"
        exit 1
      fi
      sleep 2
    done
    if [ "${ready}" != "1" ]; then
      echo "[ERROR] GPU ${gpu} port ${port} timed out waiting for /health"
      tail -n 30 "${LOG_DIR}/extract_gpu${gpu}.log"
      exit 1
    fi
    echo "[wait] GPU ${gpu} port ${port} HEALTHY ($(( $(date +%s) - t0 ))s)"
  done
  echo "[start] All ${LAUNCH_COUNT} server(s) READY!"
}

case "${CMD}" in
  prewarm) _prewarm ;;
  start) _start ;;
  stop) _stop ;;
  *) echo "Usage: $0 {prewarm|start|stop}" >&2; exit 1 ;;
esac
