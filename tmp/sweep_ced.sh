#!/bin/bash
# CED+MoE 稳定后的热扫描：BMM_CHUNK × fp8（不重启，全部走 /h/probe/xts_env）
LOG=/h/probe/sweep_ced.log; : > "$LOG"
cd /h
b() { PYTHONPATH=/opt/py52 timeout 400 python3.10 -u bench_prefill.py --ids /h/ids_200k.json --len 8192 --port 31010 --repeat 1 2>&1 | tail -1; }
h() { curl -s -m 4 -o /dev/null -w '%{http_code}' http://127.0.0.1:31010/health; }
for fp8 in 0 1; do
  for bn in 8 16 24 32; do
    printf "GPU_PREFILL_CHUNK=16\nMOE_FP8=%s\nBMM_CHUNK=%s\n" "$fp8" "$bn" > /h/probe/xts_env
    echo "== fp8=$fp8 bmm_n=$bn  h_before=$(h)" >> "$LOG"
    b >> "$LOG"
    echo "   h_after=$(h)" >> "$LOG"
    [ "$(h)" = "200" ] || { echo "   -> CRASH, abort" >> "$LOG"; exit 0; }
  done
done
printf "GPU_PREFILL_CHUNK=16\nMOE_FP8=0\n" > /h/probe/xts_env
echo done >> "$LOG"
