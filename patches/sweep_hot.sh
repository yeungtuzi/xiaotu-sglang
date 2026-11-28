#!/bin/bash
# J376：在当前最优配置上做**热切换** A/B（不需要重启），每档 2 个请求。
# 基线：DENSE_ALL=1 MOE_FUSE=0 BMM_CHUNK=64 GPU_PREFILL_CHUNK=64  ⇒ 818 tok/s
E=/h/probe/xts_env
run() {
  NAME="$1"; shift
  printf "GPU_PREFILL_CHUNK=%s\nBMM_CHUNK=%s\nMOE_FP8=1\nGPU_PREFILL_DOUBLE=1\nDENSE_ALL=%s\nPHASE_TIMING=0\nMOE_FUSE=%s\nMOE_GSEL_STREAM=0\nPREFILL_GPU_MIN_TOKENS=64\nOP_TIMING=0\nMLA_HEAD_BLOCK=4\n" "$2" "$3" "$1" "$4" > $E
  cd /h
  PYTHONPATH=/opt/py52 timeout 200 python3.10 -u bench_prefill.py --ids /h/ids_20k.json \
      --len 8192 --port 31010 --repeat 2 > /h/probe/sweep_$NAME.log 2>&1
  echo "### $NAME  (DENSE_ALL=$1 chunk=$2 bmm=$3 fuse=$4)"
  grep trial /h/probe/sweep_$NAME.log | tail -2
}
run base 1 64 64 0
run noDense 0 64 64 0
run fuse 1 64 64 1
run chunk96 1 96 64 0
run bmm128 1 64 128 0
run fuseNoDense 0 64 64 1
echo SWEEP_HOT_DONE
