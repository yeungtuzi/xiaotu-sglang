#!/bin/bash
ulimit -c 0 2>/dev/null || true

export MUSA_HOME=/opt/musa52/musa
export PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
export PYTHONPATH=/opt/py52:/h/sgl-musa-0516/python
export MUSA_VISIBLE_DEVICES=${MUSA_VISIBLE_DEVICES:-0}

export TORCHDYNAMO_DISABLE=1
export MCCL_PROTOS=2
export MCCL_GRAPH_MIXING_SUPPORT=0
export MCCL_LAUNCH_RACE_FATAL=0
export SGLANG_MUSA_USE_JIT_ALL_REDUCE=0
export SGLANG_ENABLE_WAR_BARRIER=1
export SGLANG_FORCE_COARSE_WAR_BARRIER=1

export QFNMX_SO_DIR=/h/musa52_so
export QFNMX_FP8_GEMV=${QFNMX_FP8_GEMV:-1}
export QFNMX_FP8_GEMV_MAXM=${QFNMX_FP8_GEMV_MAXM:-2}
export QFNMX_BF16_GEMV=${QFNMX_BF16_GEMV:-1}
export QFNMX_BF16_GEMV_MINK=${QFNMX_BF16_GEMV_MINK:-1024}
export QFNMX_BF16_GEMV_MAXN=${QFNMX_BF16_GEMV_MAXN:-1024}
export QFNMX_BF16_GEMV_MAXM=${QFNMX_BF16_GEMV_MAXM:-2}
export QFNMX_BF16_SWIGLU=${QFNMX_BF16_SWIGLU:-1}
export QFNMX_BF16_SWIGLU_MAXM=${QFNMX_BF16_SWIGLU_MAXM:-5}
export QFNMX_GDN_WARPS=${QFNMX_GDN_WARPS:-8}
export QFNMX_MUSA_POOL=${QFNMX_MUSA_POOL:-0}
export MUSA_GRAPH_ARENA=1
export MUSA_GRAPH_ALLOC=1
export QFNMX_MTP_TIMER=${QFNMX_MTP_TIMER:-0}
export QFNMX_GRAPH_PROF=${QFNMX_GRAPH_PROF:-0}
export QFNMX_PROF_MODE=${QFNMX_PROF_MODE:-}
export QFNMX_PROF_AT=${QFNMX_PROF_AT:-6}
export QFNMX_PROF_SHAPES=${QFNMX_PROF_SHAPES:-1}
export QFNMX_PROF_TOPN=${QFNMX_PROF_TOPN:-50}

PORT=${PORT:-31004}
TP_SIZE=${TP_SIZE:-1}
MEM_FRACTION=${MEM_FRACTION:-0.82}
PAGE_SIZE=${PAGE_SIZE:-64}
CUDA_GRAPH_MAX_BS_DECODE=${CUDA_GRAPH_MAX_BS_DECODE:-8}
DECODE_LOG_INTERVAL=${DECODE_LOG_INTERVAL:-1}
MAX_RUNNING_REQUESTS=${MAX_RUNNING_REQUESTS:-}

DISABLE_SPEC=${DISABLE_SPEC:-0}
SPEC_ALGO=${SPEC_ALGO:-NEXTN}
SPEC_STEPS=${SPEC_STEPS:-3}
SPEC_TOPK=${SPEC_TOPK:-1}
SPEC_DRAFT_TOKENS=${SPEC_DRAFT_TOKENS:-4}

MTP_PR_SLOTS=${MTP_PR_SLOTS:-0}
MTP_PR_VERSION=${MTP_PR_VERSION:-}
MTP_PR_EXPAND_SLOTS=${MTP_PR_EXPAND_SLOTS:-}
MTP_PR_SELF_QUERY_RANK=${MTP_PR_SELF_QUERY_RANK:-}
MTP_PR_HALT_BIAS_INIT=${MTP_PR_HALT_BIAS_INIT:-}
MTP_PR_SCORE_SCALE=${MTP_PR_SCORE_SCALE:-}
MTP_PR_WEIGHTS_PATH=${MTP_PR_WEIGHTS_PATH:-}

LOG_FILE=${LOG_FILE:-/h/qwen38_27b_pr/results/server.log}
EXTRA_ARGS=${EXTRA_ARGS:-}

ARGS=(
  --model-path /data/models/Qwen/Qwen3.8-27B-FP8
  --trust-remote-code
  --tp-size "${TP_SIZE}"
  --host 127.0.0.1
  --port "${PORT}"
  --mm-attention-backend sdpa
  --mem-fraction-static "${MEM_FRACTION}"
  --page-size "${PAGE_SIZE}"
  --disable-radix-cache
  --mamba-radix-cache-strategy extra_buffer
  --chunked-prefill-size 32768
  --cuda-graph-backend-decode full
  --cuda-graph-max-bs-decode "${CUDA_GRAPH_MAX_BS_DECODE}"
  --decode-log-interval "${DECODE_LOG_INTERVAL}"
)

if [ -n "${MAX_RUNNING_REQUESTS}" ]; then
  ARGS+=(--max-running-requests "${MAX_RUNNING_REQUESTS}")
fi

if [ "${DISABLE_SPEC}" != "1" ]; then
  ARGS+=(
    --speculative-algorithm "${SPEC_ALGO}"
    --speculative-num-steps "${SPEC_STEPS}"
    --speculative-eagle-topk "${SPEC_TOPK}"
    --speculative-num-draft-tokens "${SPEC_DRAFT_TOKENS}"
  )
  if [ "${MTP_PR_SLOTS}" -gt 0 ] 2>/dev/null; then
    ARGS+=(--mtp-pr-slots "${MTP_PR_SLOTS}")
    if [ -n "${MTP_PR_VERSION}" ]; then
      ARGS+=(--mtp-pr-version "${MTP_PR_VERSION}")
    fi
    if [ -n "${MTP_PR_EXPAND_SLOTS}" ]; then
      ARGS+=(--mtp-pr-expand-slots "${MTP_PR_EXPAND_SLOTS}")
    fi
    if [ -n "${MTP_PR_SELF_QUERY_RANK}" ]; then
      ARGS+=(--mtp-pr-self-query-rank "${MTP_PR_SELF_QUERY_RANK}")
    fi
    if [ -n "${MTP_PR_HALT_BIAS_INIT}" ]; then
      ARGS+=(--mtp-pr-halt-bias-init "${MTP_PR_HALT_BIAS_INIT}")
    fi
    if [ -n "${MTP_PR_SCORE_SCALE}" ]; then
      ARGS+=(--mtp-pr-score-scale "${MTP_PR_SCORE_SCALE}")
    fi
    if [ -n "${MTP_PR_WEIGHTS_PATH}" ]; then
      ARGS+=(--mtp-pr-weights-path "${MTP_PR_WEIGHTS_PATH}")
    fi
  fi
fi

if [ -n "${EXTRA_ARGS}" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${EXTRA_ARGS})
  ARGS+=("${EXTRA_ARR[@]}")
fi

mkdir -p "$(dirname "${LOG_FILE}")"
cd /h
exec python3.10 -u -m sglang.launch_server "${ARGS[@]}" > "${LOG_FILE}" 2>&1
