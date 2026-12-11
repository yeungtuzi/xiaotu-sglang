#!/bin/bash
ulimit -c 0 2>/dev/null || true
export MUSA_HOME=/opt/musa52/musa
export PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
export PYTHONPATH=/opt/py52:/h/sgl-musa-0516/python
export MUSA_VISIBLE_DEVICES=${MUSA_VISIBLE_DEVICES:-0,1}
export TORCHDYNAMO_DISABLE=1
export MCCL_PROTOS=2
export MCCL_GRAPH_MIXING_SUPPORT=0
export MCCL_LAUNCH_RACE_FATAL=0
export SGLANG_MUSA_USE_JIT_ALL_REDUCE=0
export SGLANG_ENABLE_WAR_BARRIER=1
export SGLANG_FORCE_COARSE_WAR_BARRIER=1
export QFNMX_SO_DIR=/h/musa52_so
export QFNMX_MOE_KERNEL=1
export QFNMX_MOE_V4=1
export QFNMX_LSA_AR=${QFNMX_LSA_AR:-1}
export QFNMX_FP8_GEMV=1
export QFNMX_FP8_GEMV_MAXM=${QFNMX_FP8_GEMV_MAXM:-4}
export QFNMX_HC_FUSED=1
export QFNMX_HC_READ_MAXM=${QFNMX_HC_READ_MAXM:-4}
export QFNMX_HC_COMBINE_MAXM=${QFNMX_HC_COMBINE_MAXM:-8}
export QFNMX_BF16_GEMV=1
export QFNMX_BF16_GEMV_MINK=1024
export QFNMX_BF16_GEMV_MAXN=1024
export QFNMX_BF16_GEMV_MAXM=2
export QFNMX_BF16_SWIGLU=1
export QFNMX_BF16_SWIGLU_MAXM=5
export QFNMX_GDN_WARPS=8
export QFNMX_QSA_EXTEND_GRAPH=${QFNMX_QSA_EXTEND_GRAPH:-1}
export QFNMX_QSA_TOPK1=1
export QFNMX_QSA_TOPK_MAXM=${QFNMX_QSA_TOPK_MAXM:-8}
export QFNMX_QSA_PACK=1
export QFNMX_QSA_PACK_MAXM=32
export QFNMX_EXPERTS_MXFP4=1
export QFNMX_PLE_OFFLOAD=1
export QFNMX_PLE_SC_LAYERS=1
export QFNMX_PLE_SC_CH=10240
export QFNMX_PLE_SC_K=9
export QFNMX_PLE_NGRAM=3
export QFNMX_PLE_EOS=248044
export QFNMX_MOE_CFG=128,32,32,4,8,2
export QFNMX_MOE_CFG_MIN_M=32
export QFNMX_MOE_PAIR=1
export QFNMX_QSA_TILE=1
export QFNMX_NO_FUSE_QUANT=0
export QFNMX_MUSA_POOL=0
export MUSA_GRAPH_ARENA=1
export MUSA_GRAPH_ALLOC=1
export QFNMX_IDX_DUMP=0
export QFNMX_FE_DUMP=0
export QFNMX_FE_MID=0
export QFNMX_FE_C3=0
export QFNMX_FE_C2=0
export QFNMX_MTP_TIMER=${QFNMX_MTP_TIMER:-0}
export QFNMX_GRAPH_PROF=0
export QFNMX_PROF_AT=6
export QFNMX_PROF_MODE=TARGET_VERIFY
export QFNMX_PROF_SHAPES=1
export QFNMX_PROF_TOPN=50
export QFNMX_GRAPH_TRACE=/h/probe/w4_tp2_mtp_fixed_trace.json
export QFNMX_CAUSAL_DUMP=0
export QFNMX_FIX_DOUBLE_AR=1
export QFNMX_SHARED_EXPERT_TP=1
export QFNMX_AR_CAPTURE_COUNT=1

PORT=${PORT:-31004}
SPEC_STEPS=${SPEC_STEPS:-3}
SPEC_DRAFT_TOKENS=${SPEC_DRAFT_TOKENS:-$((SPEC_STEPS + 1))}
LOG_FILE=${LOG_FILE:-/h/looped_mtp/exp.log}
DRAFT_MODEL_PATH=${DRAFT_MODEL_PATH:-}
DRAFT_MODEL_QUANT=${DRAFT_MODEL_QUANT:-}
USE_REJ_SAMPLING=${USE_REJ_SAMPLING:-0}
MTP_LOOP_STEPS=${MTP_LOOP_STEPS:-}
MTP_LOOP_MODE=${MTP_LOOP_MODE:-}
MTP_LOOP_GATE=${MTP_LOOP_GATE:-}
MTP_LOOP_ANCHOR=${MTP_LOOP_ANCHOR:-}
MTP_LOOP_EXTEND=${MTP_LOOP_EXTEND:-1}
MTP_LOOP_GATE_TYPE=${MTP_LOOP_GATE_TYPE:-}
MTP_USE_SELF_QUERY=${MTP_USE_SELF_QUERY:-0}
MTP_SELF_QUERY_RANK=${MTP_SELF_QUERY_RANK:-}
MTP_LOOP_MIX_MODE=${MTP_LOOP_MIX_MODE:-}
MTP_HALT_BIAS_INIT=${MTP_HALT_BIAS_INIT:-}
MTP_LOOP_ACTIVE_STEPS=${MTP_LOOP_ACTIVE_STEPS:-}
MTP_ROUND_FFN_SIZE=${MTP_ROUND_FFN_SIZE:-}
MTP_ROUND_FFN_LAYERS=${MTP_ROUND_FFN_LAYERS:-}
MTP_ROUND_ATTN_LORA_RANK=${MTP_ROUND_ATTN_LORA_RANK:-}
DISABLE_SPEC=${DISABLE_SPEC:-0}
ENABLE_RETURN_HIDDEN=${ENABLE_RETURN_HIDDEN:-0}
CUDA_GRAPH_MAX_BS_DECODE=${CUDA_GRAPH_MAX_BS_DECODE:-8}
DECODE_LOG_INTERVAL=${DECODE_LOG_INTERVAL:-1}
MAX_RUNNING_REQUESTS=${MAX_RUNNING_REQUESTS:-}
export QFNMX_HS_BIN_DIR=${QFNMX_HS_BIN_DIR:-}
EXTRA_ARGS=${EXTRA_ARGS:-}

ARGS=(
  --model-path /data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4
  --trust-remote-code
  --tp-size 2
  --host 127.0.0.1
  --port "${PORT}"
  --mm-attention-backend sdpa
  --mem-fraction-static 0.78
  --page-size 64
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
    --speculative-algorithm NEXTN
    --speculative-num-steps "${SPEC_STEPS}"
    --speculative-eagle-topk 1
    --speculative-num-draft-tokens "${SPEC_DRAFT_TOKENS}"
  )
fi
if [ "${ENABLE_RETURN_HIDDEN}" = "1" ]; then
  ARGS+=(--enable-return-hidden-states)
fi

if [ -n "${DRAFT_MODEL_PATH}" ]; then
  ARGS+=(--speculative-draft-model-path "${DRAFT_MODEL_PATH}")
fi
if [ -n "${DRAFT_MODEL_QUANT}" ]; then
  ARGS+=(--speculative-draft-model-quantization "${DRAFT_MODEL_QUANT}")
fi
if [ "${USE_REJ_SAMPLING}" = "1" ]; then
  ARGS+=(--speculative-use-rejection-sampling)
fi
if [ -n "${MTP_LOOP_STEPS}" ]; then
  ARGS+=(--mtp-loop-steps "${MTP_LOOP_STEPS}")
fi
if [ -n "${MTP_LOOP_MODE}" ]; then
  ARGS+=(--mtp-loop-mode "${MTP_LOOP_MODE}")
fi
if [ -n "${MTP_LOOP_GATE}" ]; then
  ARGS+=(--mtp-loop-gate "${MTP_LOOP_GATE}")
fi
if [ -n "${MTP_LOOP_ANCHOR}" ]; then
  ARGS+=(--mtp-loop-anchor "${MTP_LOOP_ANCHOR}")
fi
if [ "${MTP_LOOP_EXTEND}" = "0" ]; then
  ARGS+=(--disable-mtp-loop-extend)
fi
if [ -n "${MTP_LOOP_GATE_TYPE}" ]; then
  ARGS+=(--mtp-loop-gate-type "${MTP_LOOP_GATE_TYPE}")
fi
if [ "${MTP_USE_SELF_QUERY}" = "1" ]; then
  ARGS+=(--mtp-use-self-query)
fi
if [ -n "${MTP_SELF_QUERY_RANK}" ]; then
  ARGS+=(--mtp-self-query-rank "${MTP_SELF_QUERY_RANK}")
fi
if [ -n "${MTP_LOOP_MIX_MODE}" ]; then
  ARGS+=(--mtp-loop-mix-mode "${MTP_LOOP_MIX_MODE}")
fi
if [ -n "${MTP_HALT_BIAS_INIT}" ]; then
  ARGS+=(--mtp-halt-bias-init "${MTP_HALT_BIAS_INIT}")
fi
if [ -n "${MTP_LOOP_ACTIVE_STEPS}" ]; then
  ARGS+=(--mtp-loop-active-steps "${MTP_LOOP_ACTIVE_STEPS}")
fi
if [ -n "${MTP_ROUND_FFN_SIZE}" ]; then
  ARGS+=(--mtp-round-ffn-size "${MTP_ROUND_FFN_SIZE}")
fi
if [ -n "${MTP_ROUND_FFN_LAYERS}" ]; then
  ARGS+=(--mtp-round-ffn-layers "${MTP_ROUND_FFN_LAYERS}")
fi
if [ -n "${MTP_ROUND_ATTN_LORA_RANK}" ]; then
  ARGS+=(--mtp-round-attn-lora-rank "${MTP_ROUND_ATTN_LORA_RANK}")
fi
if [ -n "${EXTRA_ARGS}" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${EXTRA_ARGS})
  ARGS+=("${EXTRA_ARR[@]}")
fi

mkdir -p "$(dirname "${LOG_FILE}")"
cd /h
exec python3.10 -u -m sglang.launch_server "${ARGS[@]}" > "${LOG_FILE}" 2>&1
