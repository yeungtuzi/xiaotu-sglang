#!/bin/bash
# 用法: lc_ladder.sh "<len1 len2 ...>" <log>
# 一次启动服务里连续跑多个长度：等健康 → 8192 预热（触发 pinning）→ 逐长度测
LENS=${1:-33000}; LOG=${2:-/h/probe/lc_ladder.log}; PORT=31010
for i in $(seq 1 150); do
  code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health || true)
  [ "$code" = "200" ] && break
  sleep 10
done
: > "$LOG"
echo "health=$code $(date +%T)" >> "$LOG"
cd /h
echo "== warmup 8192" >> "$LOG"
PYTHONPATH=/opt/py52 timeout 900 python3.10 -u bench_prefill.py --ids /h/ids_200k.json \
  --len 8192 --port $PORT --repeat 1 >> "$LOG" 2>&1
for L in $LENS; do
  echo "== target $L $(date +%T)" >> "$LOG"
  PYTHONPATH=/opt/py52 timeout 2400 python3.10 -u bench_prefill.py --ids /h/ids_200k.json \
    --len "$L" --port $PORT --repeat 1 >> "$LOG" 2>&1
  # 一次崩溃就停，别让后面的长度白跑
  if ! curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health | grep -q 200; then
    echo "== service unhealthy after $L, stop" >> "$LOG"; break
  fi
done
echo "== done $(date +%T)" >> "$LOG"
