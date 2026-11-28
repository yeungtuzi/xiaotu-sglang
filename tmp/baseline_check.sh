#!/bin/bash
# 已知良好配置（J299）的稳定性与吞吐复核：连发 4 个 8192
LOG=/h/probe/baseline_check.log; : > "$LOG"
cd /h
h() { curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:31010/health; }
for i in $(seq 1 150); do [ "$(h)" = "200" ] && break; sleep 10; done
echo "startup h=$(h)" >> "$LOG"
printf "GPU_PREFILL_CHUNK=64\nMOE_FP8=1\nBMM_CHUNK=64\nSPLIT_FAST=0\n" > /h/probe/xts_env
for k in 1 2 3 4; do
  echo "== run$k h=$(h)" >> "$LOG"
  PYTHONPATH=/opt/py52 timeout 500 python3.10 -u bench_prefill.py --ids /h/ids_200k.json \
     --len 8192 --port 31010 --repeat 1 2>&1 | tail -1 >> "$LOG"
  echo "   h_after=$(h)" >> "$LOG"
done
echo done >> "$LOG"
