#!/bin/bash
ulimit -c 0 2>/dev/null || true
export MUSA_HOME=/opt/musa52/musa
export PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
export PYTHONPATH=/opt/py52:/h/sgl-musa-0516/python
export MUSA_VISIBLE_DEVICES=0,1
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
export QFNMX_LSA_AR=1
export QFNMX_FP8_GEMV=1
export QFNMX_FP8_GEMV_MAXM=4
export QFNMX_HC_FUSED=1
export QFNMX_HC_READ_MAXM=4
export QFNMX_HC_COMBINE_MAXM=8
export QFNMX_BF16_GEMV=1
export QFNMX_BF16_GEMV_MINK=1024
export QFNMX_BF16_GEMV_MAXN=1024
export QFNMX_BF16_GEMV_MAXM=2
export QFNMX_BF16_SWIGLU=1
export QFNMX_BF16_SWIGLU_MAXM=5
export QFNMX_GDN_WARPS=8
export QFNMX_QSA_EXTEND_GRAPH=1
export QFNMX_QSA_TOPK1=1
export QFNMX_QSA_TOPK_MAXM=8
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
SPEC_DRAFT_TOKENS=${SPEC_DRAFT_TOKENS:-4}
LOG_FILE=${LOG_FILE:-/h/looped_mtp/p1_tp2_e2e.log}

mkdir -p "$(dirname "${LOG_FILE}")"
cd /h
exec python3.10 -u -m sglang.launch_server \
  --model-path /data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4 \
  --trust-remote-code --tp-size 2 --host 127.0.0.1 --port "${PORT}" \
  --mm-attention-backend sdpa \
  --mem-fraction-static 0.78 --page-size 64 --disable-radix-cache \
  --mamba-radix-cache-strategy extra_buffer --chunked-prefill-size 32768 \
  --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 8 \
  --speculative-algorithm NEXTN --speculative-num-steps "${SPEC_STEPS}" \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens "${SPEC_DRAFT_TOKENS}" \
  --decode-log-interval 1 > "${LOG_FILE}" 2>&1
