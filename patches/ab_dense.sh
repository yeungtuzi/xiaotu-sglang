#!/bin/bash
# J381：MOE_DENSE_ROWS 的 A/B（off → on → off），同一进程内跑，控制进程年龄漂移。
E=/h/probe/xts_env
base() {
  printf "GPU_PREFILL_CHUNK=64\nBMM_CHUNK=64\nMOE_FP8=1\nGPU_PREFILL_DOUBLE=1\nDENSE_ALL=1\nPHASE_TIMING=0\nMOE_FUSE=0\nMOE_GSEL_STREAM=0\nPREFILL_GPU_MIN_TOKENS=64\nMLA_HEAD_BLOCK=4\n" > $E
}
run() {
  cd /h
  PYTHONPATH=/opt/py52 timeout 200 python3.10 -u bench_prefill.py --ids /h/ids_20k.json \
    --len 8192 --port 31010 --repeat 2 > /h/probe/ab_$1.log 2>&1
  echo "### $1"
  grep trial /h/probe/ab_$1.log | tail -2
}
base;                        run off1
base; echo MOE_DENSE_ROWS=1 >> $E; run on1
base;                        run off2
base; echo MOE_DENSE_ROWS=1 >> $E; run on2
echo AB_DENSE_DONE
