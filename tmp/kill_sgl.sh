#!/bin/bash
# 彻底清理 sglang 进程：TERM → 等 → KILL → 校验
pids=$(ps -eo pid,args | grep '[s]glang.launch' | awk '{print $1}')
echo "term: $pids"
for p in $pids; do kill -TERM "$p" 2>/dev/null; done
for i in $(seq 1 20); do
  [ -z "$(ps -eo pid,args | grep '[s]glang.launch' | awk '{print $1}')" ] && break
  sleep 1
done
pids=$(ps -eo pid,args | grep '[s]glang.launch' | awk '{print $1}')
if [ -n "$pids" ]; then
  echo "kill -9: $pids"
  for p in $pids; do kill -KILL "$p" 2>/dev/null; done
  sleep 5
fi
left=$(ps -eo pid,args | grep -c '[s]glang.launch')
echo "left=$left"
