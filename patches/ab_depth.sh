#!/bin/bash
# J396：MoE 逐 chunk DMA 的流水深度 A/B（GPU_PREFILL_DEPTH 热读，不用重启）
E=/h/probe/xts_env
run() {
  sed -i "/^GPU_PREFILL_DEPTH=/d" $E
  [ "$1" != "2" ] && echo "GPU_PREFILL_DEPTH=$1" >> $E
  cd /h
  PYTHONPATH=/opt/py52 timeout 220 python3.10 -u bench_prefill.py --ids /h/ids_20k.json \
    --len 8192 --port 31010 --repeat 2 > /h/probe/ab_dp_$1.log 2>&1
  echo "### depth=$1"
  grep trial /h/probe/ab_dp_$1.log | tail -2
}
run 2
run 3
run 4
sed -i "/^GPU_PREFILL_DEPTH=/d" $E
echo AB_DEPTH_DONE
