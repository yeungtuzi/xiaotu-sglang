#!/bin/bash
# 一次重启：归因 355 ms/层（MOE_SKIP 热切换 + cls-tick），最后再做「长上下文+MoE」崩溃测试
LOG=/h/probe/batch2.log
: > "$LOG"
cd /h
for i in $(seq 1 150); do
  c=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:31010/health || true)
  [ "$c" = "200" ] && break
  sleep 10
done
[ "$c" = "200" ] || { echo "startup failed c=$c" >> "$LOG"; exit 1; }
echo "== health ok $(date +%T)" >> "$LOG"
bench() { PYTHONPATH=/opt/py52 timeout 900 python3.10 -u bench_prefill.py --ids /h/ids_200k.json --len "$1" --port 31010 --repeat "$2" 2>&1 | grep -a "=>" | tail -1; }
mark() { echo "== $1 $(date +%T)" >> "$LOG"; }

printf "GPU_PREFILL_CHUNK=64\n" > /h/probe/xts_env
mark C1_8192_moe
bench 8192 2 >> "$LOG"

mark C2_8192_skip
printf "GPU_PREFILL_CHUNK=64\nMOE_SKIP=1\n" > /h/probe/xts_env
bench 8192 1 >> "$LOG"
sleep 2
mark C2_b_class_ticks
grep -a "cls-tick" /h/probe/ds41f_lc.log | tail -6 | cut -c1-200 >> "$LOG"

mark C2c_8192_dumplayers
printf "GPU_PREFILL_CHUNK=64\nDUMP_LAYERS=1\n" > /h/probe/xts_env
bench 8192 1 >> "$LOG"
grep -a "\[layers\]" /h/probe/ds41f_lc.log | tail -3 | cut -c1-400 >> "$LOG"
printf "GPU_PREFILL_CHUNK=64\n" > /h/probe/xts_env

mark C3_8192_fp8probe
# 关掉 skip，跑 33000（长上下文 + MoE，预期崩）
printf "GPU_PREFILL_CHUNK=64\nMOE_SKIP=0\n" > /h/probe/xts_env
bench 33000 1 >> "$LOG"
curl -s -m 5 -o /dev/null -w 'health=%{http_code}\n' http://127.0.0.1:31010/health >> "$LOG" 2>&1
mark done
