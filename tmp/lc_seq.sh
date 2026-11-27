#!/bin/bash
# 用法: lc_seq.sh <len> <log>；等健康 → 8192 预热（触发 pinning）→ 跑目标长度
LEN=${1:-36864}
LOG=${2:-/h/probe/lc_seq.log}
for i in $(seq 1 120); do
  code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:31010/health || true)
  [ "$code" = "200" ] && break
  sleep 10
done
echo "health=$code" > "$LOG"
cd /h
PYTHONPATH=/opt/py52 timeout 600 python3.10 -u bench_prefill.py --ids /h/ids_200k.json --len 8192 --port 31010 --repeat 1 >> "$LOG" 2>&1
echo "=== warmup done" >> "$LOG"
PYTHONPATH=/opt/py52 timeout 2400 python3.10 -u bench_prefill.py --ids /h/ids_200k.json --len "$LEN" --port 31010 --repeat 1 >> "$LOG" 2>&1
