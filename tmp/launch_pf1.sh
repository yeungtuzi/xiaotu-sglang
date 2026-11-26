#!/bin/bash
# prefill 基准配置（GPU 预填 + pinned 权重/scales + split_fast），decode 关掉重活
export TAG=${TAG:-pf1} GPU=1 TP=1 MINTOK=64
export XTS_MOE_MODE=prefill_gpu
export XTS_GPU_PREFILL_BULK=1
export XTS_PREFILL_GPU_MIN_TOKENS=64
export XTS_DENSE_ALL=${DENSE_ALL:-0}
export XTS_BMM_CHUNK=${BMM_CHUNK:-0}
export XTS_MOE_SKIP=${SKIP:-0}
export XTS_MOE_KERNEL=${KERNEL:-}
export XTS_GPU_PREFILL_CHUNK=${PCHUNK:-32}
export XTS_GPU_PREFILL_DOUBLE=${DOUBLE:-0}
export XTS_GPU_PREFILL_PIPE=0
export XTS_GPU_PREFILL_PIPE=${PIPE:-0}
export XTS_PIN_WEIGHTS_GB=200 XTS_PIN_SCALES=1 XTS_SPLIT_FAST=1
export XTS_KSTORE_FUSED=0 XTS_QFUSED=0 XTS_STEP_TIMING=1 XTS_PHASE_TIMING=1
export LOG=/h/probe/ds41f_${TAG}.log
bash /h/launch_ds41f.sh
