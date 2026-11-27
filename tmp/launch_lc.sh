#!/bin/bash
ulimit -c 0 2>/dev/null || true   # 禁止 core dump（apport 会写 40-70GB）
# 长上下文测试：放宽 watchdog，固定 chunked-prefill 8192
export TAG=${TAG:-lc} GPU=1 TP=1 MINTOK=64
export XTS_MOE_MODE=prefill_gpu
export XTS_GPU_PREFILL_BULK=1
export XTS_PREFILL_GPU_MIN_TOKENS=64
export XTS_DENSE_ALL=${DENSE_ALL:-1}
export XTS_MOE_SKIP=${SKIP:-0}
export XTS_GPU_PREFILL_CHUNK=${PCHUNK:-64}
export XTS_GPU_PREFILL_DOUBLE=${DOUBLE:-1}
export XTS_PIN_WEIGHTS_GB=${PINW:-340}
export PIN_WEIGHTS_GB=${PINW:-340}
export XTS_PIN_SCALES=1
export XTS_SPLIT_FAST=1
export XTS_FAULTHANDLER=${FH:-1}
export XTS_STALL_DUMP=${STALL:-0}
export QFNMX_STORE_UPSTREAM=${STORE_UPSTREAM:-0}
if [ -n "${LAUNCH_BLOCKING:-}" ]; then export MUSA_LAUNCH_BLOCKING=${LAUNCH_BLOCKING}; fi
export XTS_KV_SYNC=${KV_SYNC:-0}
export XTS_GPU_PREFILL_DEPTH=${DEPTH:-2}
export XTS_MLA_IDX_DEBUG=${MLA_IDX_DEBUG:-0}
export XTS_MLA_IDX_CLAMP=${MLA_IDX_CLAMP:-0}
export XTS_KSTORE_FUSED=0
export XTS_QFUSED=0
export XTS_PHASE_TIMING=${PHASE:-0}
export LOG=/h/probe/ds41f_${TAG}.log
EXTRA_SWA=""
EXTRA_SWA=""
if [ "${SWA_OFF:-0}" = "1" ]; then EXTRA_SWA="--disable-hybrid-swa-memory"; fi
if [ -n "${SWA_RATIO:-}" ]; then EXTRA_SWA="$EXTRA_SWA --swa-full-tokens-ratio ${SWA_RATIO}"; fi
export EXTRA_OVERRIDE="--engram-config {\"placement\":\"cpu\"} --skip-server-warmup --watchdog-timeout 1800 --chunked-prefill-size ${CHUNK:-8192} $EXTRA_SWA"
bash /h/launch_ds41f.sh
