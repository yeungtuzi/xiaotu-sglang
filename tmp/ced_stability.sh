#!/bin/bash
# CED 稳定性二分：单请求出数后，是"收尾崩"还是"第二次请求崩"？
# 用法（宿主侧）：docker exec -d sgl52run bash /h/ced_stability.sh
set -u
LOG=/h/probe/ced_stab.log
: > "$LOG"
cd /h
w() { echo "$1" >> "$LOG"; }
h() { curl -s -m 4 -o /dev/null -w '%{http_code}' http://127.0.0.1:31010/health; }

for i in $(seq 1 150); do
  [ "$(h)" = "200" ] && break
  sleep 10
done
w "startup health=$(h)"
[ "$(h)" = "200" ] || exit 1

bench() { PYTHONPATH=/opt/py52 timeout 600 python3.10 -u bench_prefill.py \
            --ids /h/ids_200k.json --len "$1" --port 31010 --repeat "$2" 2>&1 | tail -2; }

w "== R1 8192"; bench 8192 1 >> "$LOG"
w "after R1 health=$(h)"

w "== R2 1024"; bench 1024 1 >> "$LOG"
w "after R2 health=$(h)"

w "== R3 8192"; bench 8192 1 >> "$LOG"
w "after R3 health=$(h)"
w done
