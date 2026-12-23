#!/bin/bash
# J354：打开 scheduler 级 [step-t]（每 batch 一行，不做 per-op 同步），关掉 MOE_DEV_TIMING
F=/h/launch_pf1.sh
cp -a "$F" "${F}.bak_j354"
sed -i 's/^export XTS_STEP_TIMING=0/export XTS_STEP_TIMING=1/' "$F"
grep -n 'STEP_TIMING\|PHASE_TIMING\|MOE_TIMING\|KSTORE' "$F"
printf "GPU_PREFILL_CHUNK=64\nBMM_CHUNK=64\nMOE_FP8=1\nGPU_PREFILL_DOUBLE=1\nDENSE_ALL=1\nPHASE_TIMING=0\nMOE_FUSE=0\nMOE_GSEL_STREAM=0\nPREFILL_GPU_MIN_TOKENS=1\n" > /h/probe/xts_env
cat /h/probe/xts_env | tr '\n' ' '
echo
