#!/bin/bash
# 验证 CTX 守卫：32768 通过，33000 被干净拒绝
LOG=/h/probe/ctx_guard.log
: > "$LOG"
for i in $(seq 1 120); do
  code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:31010/health || true)
  [ "$code" = "200" ] && break
  sleep 10
done
echo "== health=$code $(date +%T)" >> "$LOG"
cd /h
echo "== 32768" >> "$LOG"
PYTHONPATH=/opt/py52 timeout 900 python3.10 -u bench_prefill.py --ids /h/ids_200k.json --len 32768 --port 31010 --repeat 1 >> "$LOG" 2>&1
echo "== 33000 (should be rejected)" >> "$LOG"
PYTHONPATH=/opt/py52 timeout 900 python3.10 -u bench_prefill.py --ids /h/ids_200k.json --len 33000 --port 31010 --repeat 1 >> "$LOG" 2>&1
echo "== done $(date +%T)" >> "$LOG"
