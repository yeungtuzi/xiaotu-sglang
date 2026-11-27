#!/bin/bash
# 一键：清场 → 启动 → 等健康 → 8192 预热 → 目标长度
LEN=${1:-33000}
LOG=${2:-/h/probe/lc_all.log}
: > "$LOG"
echo "== kill leftovers" >> "$LOG"
pkill -f lc_seq.sh; pkill -f bench_prefill
bash /h/kill_sgl.sh >> "$LOG" 2>&1
sleep 10
echo "== launch" >> "$LOG"
nohup bash /h/launch_lc.sh >/dev/null 2>&1 &
for i in $(seq 1 150); do
  code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:31010/health || true)
  [ "$code" = "200" ] && break
  sleep 10
done
echo "== health=$code at $(date +%T)" >> "$LOG"
cd /h
echo "== warmup 8192" >> "$LOG"
PYTHONPATH=/opt/py52 timeout 600 python3.10 -u bench_prefill.py --ids /h/ids_200k.json --len 8192 --port 31010 --repeat 1 >> "$LOG" 2>&1
echo "== target $LEN at $(date +%T)" >> "$LOG"
PYTHONPATH=/opt/py52 timeout 2400 python3.10 -u bench_prefill.py --ids /h/ids_200k.json --len "$LEN" --port 31010 --repeat 1 >> "$LOG" 2>&1
echo "== done $(date +%T)" >> "$LOG"
