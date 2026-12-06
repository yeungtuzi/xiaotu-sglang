#!/usr/bin/env bash
set -eo pipefail
ulimit -c 0 2>/dev/null || true

export MUSA_HOME=/opt/musa52/musa
export PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
export PYTHONPATH=/opt/py52:/h/sgl-qwen4-s5000/python

export TORCHDYNAMO_DISABLE=1
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0}"
export QFNMX_SO_DIR="${QFNMX_SO_DIR:-/h/musa52_qwen4_so}"
export QFNMX_MOE_KERNEL="${QFNMX_MOE_KERNEL:-0}"
export QFNMX_PLE_OFFLOAD="${QFNMX_PLE_OFFLOAD:-1}"
export QFNMX_PLE_HOST_GATHER="${QFNMX_PLE_HOST_GATHER:-1}"
export QFNMX_MUSA_POOL="${QFNMX_MUSA_POOL:-0}"
export MUSA_GRAPH_ARENA="${MUSA_GRAPH_ARENA:-1}"
export MUSA_GRAPH_ALLOC="${MUSA_GRAPH_ALLOC:-1}"

# S5000 Qwen4-35B-A3B-NVFP4 optimizations (Rowwise FP8 lm_head, large-M zero-sync BF16 MoE, MTP NVFP4, Direct Paged QSA)
export XTS_QWEN4_S5000_OPT="${XTS_QWEN4_S5000_OPT:-1}"
export XTS_NVFP4_GEMV_MAX_M="${XTS_NVFP4_GEMV_MAX_M:-32}"
export XTS_S5000_QSA_PAGED="${XTS_S5000_QSA_PAGED:-1}"

# Fused HyperConnection (hs=2048, L=256, M<=16)
export QFNMX_HC_FUSED="${QFNMX_HC_FUSED:-1}"
export QFNMX_HC_READ_MAXM="${QFNMX_HC_READ_MAXM:-16}"
export QFNMX_HC_COMBINE_MAXM="${QFNMX_HC_COMBINE_MAXM:-16}"

# GDN & QSA microkernel fast paths
export QFNMX_GDN_WARPS="${QFNMX_GDN_WARPS:-8}"
export QFNMX_QSA_PACK="${QFNMX_QSA_PACK:-1}"
export QFNMX_QSA_PACK_MAXM="${QFNMX_QSA_PACK_MAXM:-32}"
export QFNMX_QSA_TOPK1="${QFNMX_QSA_TOPK1:-1}"
export QFNMX_QSA_TOPK_MAXM="${QFNMX_QSA_TOPK_MAXM:-16}"
export QFNMX_QSA_TILE="${QFNMX_QSA_TILE:-1}"

# BF16 shared_expert SwiGLU + GEMV (mink=512, maxn=1024 + down_proj [2048,512], M<=8)
export QFNMX_BF16_GEMV="${QFNMX_BF16_GEMV:-1}"
export QFNMX_BF16_GEMV_MINK="${QFNMX_BF16_GEMV_MINK:-512}"
export QFNMX_BF16_GEMV_MAXN="${QFNMX_BF16_GEMV_MAXN:-1024}"
export QFNMX_BF16_GEMV_MAXM="${QFNMX_BF16_GEMV_MAXM:-8}"
export QFNMX_BF16_SWIGLU="${QFNMX_BF16_SWIGLU:-1}"
export QFNMX_BF16_SWIGLU_MAXM="${QFNMX_BF16_SWIGLU_MAXM:-8}"

MODEL_PATH="${MODEL_PATH:-/data/models/Qwen/Qwen4-35B-A3B-NVFP4}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_PATH}/tokenizer-compat}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-31040}"
LOG_FILE="${QWEN4_LOG:-/h/probe/qwen4_nvfp4_gpu4.log}"
ENABLE_MTP="${ENABLE_MTP:-0}"
ADAPTIVE_CFG="${ADAPTIVE_CFG:-/h/sgl-qwen4-s5000/tools/qwen4_s5000_adaptive_mtp.json}"

mkdir -p "$(dirname "$LOG_FILE")"
cd /h

EXTRA_ARGS=()
if [[ "${ENABLE_MTP}" == "1" ]]; then
  export QFNMX_QSA_EXTEND_GRAPH="${QFNMX_QSA_EXTEND_GRAPH:-1}"
  export SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND="${SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND:-1}"
  export SGLANG_ENABLE_WAR_BARRIER="${SGLANG_ENABLE_WAR_BARRIER:-1}"
  export SGLANG_FORCE_COARSE_WAR_BARRIER="${SGLANG_FORCE_COARSE_WAR_BARRIER:-1}"
  EXTRA_ARGS+=(
    --mamba-radix-cache-strategy extra_buffer
    --speculative-algorithm NEXTN
    --speculative-num-steps "${SPEC_STEPS:-3}"
    --speculative-eagle-topk 1
    --speculative-num-draft-tokens "${SPEC_DRAFT_TOKENS:-4}"
  )
  if [[ "${ENABLE_ADAPTIVE_MTP:-1}" == "1" && -f "${ADAPTIVE_CFG}" ]]; then
    EXTRA_ARGS+=(
      --speculative-adaptive
      --speculative-adaptive-config "${ADAPTIVE_CFG}"
    )
  fi
fi

exec python3.10 -u -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --tokenizer-path "${TOKENIZER_PATH}" \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --trust-remote-code \
  --language-only \
  --tp-size 1 \
  --dtype bfloat16 \
  --kv-cache-dtype "${KV_CACHE_DTYPE:-fp8_e4m3}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --mem-fraction-static "${MEM_FRAC:-0.85}" \
  --page-size 64 \
  --disable-radix-cache \
  --chunked-prefill-size 8192 \
  --max-running-requests "${MAX_RUNNING_REQS:-64}" \
  --cuda-graph-backend-decode full \
  --cuda-graph-bs-decode 1 2 4 8 12 16 24 32 48 64 \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  "${EXTRA_ARGS[@]}" \
  "$@" > "${LOG_FILE}" 2>&1
