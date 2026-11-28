#!/bin/bash
# J363：扫 (num_warps, num_stages)，每档 2 个请求
for CFG in "4 2" "8 2" "8 3" "4 3"; do
  W=$(echo $CFG | cut -d' ' -f1); S=$(echo $CFG | cut -d' ' -f2)
  echo "$W $S" > /h/probe/mla_tune
  cd /h
  PYTHONPATH=/opt/py52 timeout 200 python3.10 -u bench_prefill.py --ids /h/ids_20k.json \
      --len 8192 --port 31010 --repeat 2 > /h/probe/bench_w${W}_s${S}.log 2>&1
  echo "=== warps=$W stages=$S"
  grep trial /h/probe/bench_w${W}_s${S}.log | tail -2
  grep "op-t] dev_forward" /h/probe/ds41f_j363.log | tail -1 | cut -c1-120
done
echo SWEEP_DONE
