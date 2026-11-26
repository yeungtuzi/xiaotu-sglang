#!/bin/bash
pids=$(ps -eo pid,args | grep '[s]glang.launch' | awk '{print $1}')
echo "killing: $pids"
for p in $pids; do kill -KILL "$p" 2>/dev/null; done
sleep 6
left=$(ps -eo pid,args | grep -c '[s]glang.launch')
echo "left=$left"
