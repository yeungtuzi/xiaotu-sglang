#!/bin/bash
# J412：在服务里热扫 band kernel 的 HB/BW/warps（mla_tune 第 7/8/9 个字段）
T=/h/probe/mla_tune
run() {
  printf "4 2 0 0 1 0 $2 $3 $4\n" > $T
  cd /h
  PYTHONPATH=/opt/py52 timeout 300 python3.10 -u bench_prefill.py --ids /h/ids_20k.json \
    --len 8192 --port 31010 --repeat 2 > /h/probe/sw_$1.log 2>&1
  echo "### $1 HB=$2 BW=$3 warps=$4"
  grep trial /h/probe/sw_$1.log | tail -2
  grep "op-t. dev_forward" /h/probe/ds41f_j411.log | tail -1 | tr ' ' '\n' | grep -E "sparse_mla|dev_forward"
}
run hb64bw64w8 64 64 8
run hb64bw64w4 64 64 4
run hb32bw64w8 32 64 8
run hb64bw32w8 64 32 8
run hb16bw64w4 16 64 4
printf "4 2 0 0 1 0 64 64 8\n" > $T
echo BAND_SWEEP_DONE
