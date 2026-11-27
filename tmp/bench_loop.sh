#!/bin/bash
# 用法: bench_loop.sh <len> <repeat> <log>
# 等健康后跑一轮基准（不重启服务）
LEN=${1:-8192}; REP=${2:-3}; LOG=${3:-/h/probe/loop.log}
for i in $(seq 1 120); do
  code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:31010/health || true)
  [ "$code" = "200" ] && break
  sleep 10
done
echo "health=$code $(date +%T)" > "$LOG"
cd /h && PYTHONPATH=/opt/py52 timeout 1200 python3.10 -u bench_prefill.py \
  --ids /h/ids_200k.json --len "$LEN" --port 31010 --repeat "$REP" >> "$LOG" 2>&1
