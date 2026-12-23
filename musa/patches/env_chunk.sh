#!/bin/bash
# 用法: env_chunk.sh <chunk> <fuse>  —— 热切换 chunk 大小与合并散射
C=${1:-64}; FU=${2:-0}
printf "GPU_PREFILL_CHUNK=$C\nBMM_CHUNK=$C\nMOE_FP8=1\nGPU_PREFILL_DOUBLE=1\nDENSE_ALL=1\nPHASE_TIMING=0\nMOE_FUSE=$FU\nMOE_GSEL_STREAM=0\nPREFILL_GPU_MIN_TOKENS=1\n" > /h/probe/xts_env
cat /h/probe/xts_env | tr '\n' ' '
echo
