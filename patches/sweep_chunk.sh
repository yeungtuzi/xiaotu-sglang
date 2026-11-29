#!/bin/bash
# J413：热扫 GPU_PREFILL_CHUNK（每层切成几个 DMA 块）—— 等待时长 1381 ms 说明粒度可能不对
E=/h/probe/xts_env
run() {
  sed -i "s/^GPU_PREFILL_CHUNK=.*/GPU_PREFILL_CHUNK=$1/" $E
  cd /h
  PYTHONPATH=/opt/py52 timeout 300 python3.10 -u bench_prefill.py --ids /h/ids_20k.json \
    --len 8192 --port 31010 --repeat 2 > /h/probe/ck_$1.log 2>&1
  echo "### chunk=$1"
  grep trial /h/probe/ck_$1.log | tail -2
  grep "op-t. dev_forward" /h/probe/ds41f_j412.log | tail -1 | tr ' ' '\n' \
    | grep -E "dev_forward|moe=|moe_dmawait"
}
run 64
run 128
run 192
run 384
sed -i "s/^GPU_PREFILL_CHUNK=.*/GPU_PREFILL_CHUNK=64/" $E
echo CHUNK_SWEEP_DONE
