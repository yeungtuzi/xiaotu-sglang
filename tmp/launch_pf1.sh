#!/bin/bash
ulimit -c 0 2>/dev/null || true   # 禁止 core dump（apport 会写 40-70GB）
# prefill 基准配置（GPU 预填 + pinned 权重/scales + split_fast）
export TAG=${TAG:-pf1} GPU=1 TP=1 MINTOK=64
export XTS_MOE_MODE=prefill_gpu
export XTS_GPU_PREFILL_BULK=1
export XTS_PREFILL_GPU_MIN_TOKENS=64
export XTS_DENSE_ALL=${DENSE_ALL:-1}
export XTS_BMM_CHUNK=${BMM_CHUNK:-0}
export XTS_MOE_SKIP=${SKIP:-0}
export XTS_MOE_KERNEL=${KERNEL:-}
export XTS_GPU_PREFILL_CHUNK=${PCHUNK:-64}
export XTS_GPU_PREFILL_DOUBLE=${DOUBLE:-1}
export XTS_GPU_PREFILL_PIPE=${PIPE:-0}
export XTS_PIN_WEIGHTS_GB=${PINW:-200}
export PIN_WEIGHTS_GB=${PINW:-200}
export XTS_PIN_SCALES=1
export XTS_SPLIT_FAST=1
export XTS_BATCH_SCATTER=${BSC:-0}
export XTS_BMM_DECOUPLE=${BMMDEC:-0}
export XTS_CLS_TICK=${CLSTICK:-0}
export XTS_STALL_DUMP=${STALL:-0}
export XTS_KSTORE_FUSED=0
export XTS_QFUSED=0
export XTS_STEP_TIMING=1
export XTS_PHASE_TIMING=1
export XTS_PHASE_CLS=${PHASE_CLS:-0}
export XTS_MOE_TIMING=1
if [ -n "${CTX:-}" ]; then export EXTRA_OVERRIDE="--engram-config {\"placement\":\"cpu\"} --skip-server-warmup --context-length ${CTX}"; fi
export LOG=/h/probe/ds41f_${TAG}.log
bash /h/launch_ds41f.sh
