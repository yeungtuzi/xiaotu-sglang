#!/bin/bash
# 用法: lc_bench.sh <len> <log>；先等健康再发请求
LEN=${1:-65536}
LOG=${2:-/h/probe/lc.log}
for i in $(seq 1 90); do
  code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:31010/health || true)
  [ "$code" = "200" ] && break
  sleep 10
done
echo "health=$code" > "$LOG"
cd /h && PYTHONPATH=/opt/py52 timeout 3000 python3.10 -u bench_prefill.py --ids /h/ids_200k.json --len "$LEN" --port 31010 --repeat 1 >> "$LOG" 2>&1
