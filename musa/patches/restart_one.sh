#!/bin/bash
# 重启服务（按精确 PID，不用 pkill -f）
P=$(ps -eo pid,args | grep "[s]glang.launch" | awk "{print \$1}" | head -1)
echo "kill=$P"
[ -n "$P" ] && kill -KILL "$P"
for i in $(seq 1 20); do sleep 2; ps -p "$P" >/dev/null 2>&1 || break; done
P2=$(ps -eo pid,args | grep "[s]glang::schedul" | grep -v defunct | awk "{print \$1}" | head -1)
[ -n "$P2" ] && kill -KILL "$P2"
sleep 8
ps -eo pid,args | grep "[s]glang" | grep -v defunct | wc -l
mthreads-gmi | sed -n "/^1 /p"
