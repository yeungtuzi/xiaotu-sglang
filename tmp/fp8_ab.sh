#!/bin/bash
LOG=/h/probe/fp8ab.log
: > "$LOG"
cd /h
for i in $(seq 1 150); do
  c=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:31010/health || true)
  [ "$c" = "200" ] && break
  sleep 10
done
[ "$c" = "200" ] || { echo "startup failed c=$c" >> "$LOG"; exit 1; }
mark() { echo "== $1 $(date +%T)" >> "$LOG"; }
bench() { PYTHONPATH=/opt/py52 timeout 900 python3.10 -u bench_prefill.py --ids /h/ids_200k.json --len 8192 --port 31010 --repeat "$1" 2>&1 | tail -2; }

printf "GPU_PREFILL_CHUNK=64\nMOE_FP8=0\n" > /h/probe/xts_env
mark A_bf16
bench 3 >> "$LOG"

printf "GPU_PREFILL_CHUNK=64\nMOE_FP8=1\n" > /h/probe/xts_env
mark B_fp8
bench 3 >> "$LOG"
grep -a "fp8-moe" /h/probe/ds41f_pf1.log | tail -3 | cut -c1-140 >> "$LOG"

printf "GPU_PREFILL_CHUNK=64\nMOE_FP8=0\n" > /h/probe/xts_env
mark C_bf16_recheck
bench 2 >> "$LOG"
mark done
