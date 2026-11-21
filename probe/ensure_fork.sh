#!/bin/bash
# 反复拉起 fork 服务直到 health=200（最多 4 次尝试），日志写 ensure.log
LOG=/home/mccuseradmin/s5000/probe/ensure.log
: > $LOG
for i in 1 2 3 4; do
  echo "=== attempt $i $(date +%H:%M:%S) ===" >> $LOG
  bash /home/mccuseradmin/s5000/probe/launch_fork_relaxed.sh >> $LOG 2>&1
  for t in $(seq 1 45); do
    sleep 10
    code=$(docker exec sgltest bash -c "curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:31003/health" 2>/dev/null)
    if [ "$code" = "200" ]; then
      echo "READY attempt=$i after ${t}0s" >> $LOG
      exit 0
    fi
    alive=$(docker exec sgltest bash -c "pgrep -f sglang.launch_server | head -1" 2>/dev/null)
    if [ -z "$alive" ]; then
      echo "died at ${t}0s (health=$code)" >> $LOG
      break
    fi
  done
done
echo "GAVE_UP" >> $LOG
exit 1
