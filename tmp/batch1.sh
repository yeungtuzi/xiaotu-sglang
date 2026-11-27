#!/bin/bash
# 一次重启里跑完：perf 扫描 + 长上下文（MOE_SKIP 开/关）对照
LOG=/h/probe/batch1.log
: > "$LOG"
cd /h
for i in $(seq 1 150); do
  c=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:31010/health || true)
  [ "$c" = "200" ] && break
  sleep 10
done
[ "$c" = "200" ] || { echo "startup failed c=$c" >> "$LOG"; exit 1; }
echo "== health ok $(date +%T)" >> "$LOG"

bench() { PYTHONPATH=/opt/py52 timeout 900 python3.10 -u bench_prefill.py --ids /h/ids_200k.json --len "$1" --port 31010 --repeat "$2" 2>&1 | grep -a "=>\\|n_req" | tail -2; }
mark() { echo "== $1 $(date +%T)" >> "$LOG"; }

mark A1_chunk64
printf "GPU_PREFILL_CHUNK=64\n" > /h/probe/xts_env
bench 8192 3 >> "$LOG"
mark A2_chunk96
printf "GPU_PREFILL_CHUNK=96\n" > /h/probe/xts_env
bench 8192 3 >> "$LOG"
mark A3_chunk64_scatter
printf "GPU_PREFILL_CHUNK=64\nBATCH_SCATTER=1\n" > /h/probe/xts_env
bench 8192 3 >> "$LOG"
mark B1_33000_skip
printf "GPU_PREFILL_CHUNK=64\nMOE_SKIP=1\n" > /h/probe/xts_env
bench 33000 1 >> "$LOG"
curl -s -m 5 -o /dev/null -w 'health=%{http_code}\n' http://127.0.0.1:31010/health >> "$LOG" 2>&1
mark B2_33000_moe
printf "GPU_PREFILL_CHUNK=64\nMOE_SKIP=0\n" > /h/probe/xts_env
bench 33000 1 >> "$LOG"
curl -s -m 5 -o /dev/null -w 'health=%{http_code}\n' http://127.0.0.1:31010/health >> "$LOG" 2>&1
mark done
