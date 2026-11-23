#!/bin/bash
# 磁盘守卫：当 / 的可用空间低于阈值（默认 30%）时，清理「我们自己的」垃圾。
# 用法：bash tools/disk_guard.sh [阈值百分比=30] [--aggressive]
# 在宿主执行（需要 sudo 删 apport 转储）：python3 tools/rc.py --host "bash tools/disk_guard.sh"
set -uo pipefail
THRESH=${1:-30}
AGGR=${2:-}
PW=mccuseradmin

free_pct() { df --output=pcent / | tail -1 | tr -dc '0-9'; }
used_pct=$(free_pct)
free=$((100 - used_pct))
echo "== / 已用 ${used_pct}%，可用 ${free}%（阈值：可用 < ${THRESH}% 才清理）"
if [ "$free" -ge "$THRESH" ]; then
  echo "== 未触发清理"
  exit 0
fi

freed_before=$(df --output=avail / | tail -1 | tr -dc '0-9')
echo "== 触发清理"

# 1) apport 核心转储（历史事故：我们的 python 崩溃产生 121 GB）
sudo -S -p "" bash -c "du -sh /var/lib/apport/coredump 2>/dev/null; rm -f /var/lib/apport/coredump/* 2>/dev/null" <<<"$PW" >/dev/null 2>&1
echo "   - apport coredump 已清"

# 2) 容器内我们自己的临时垃圾（triton autotune / tvm 缓存）
docker exec sgltest bash -c 'rm -f /tmp/*.json.tmp; rm -rf /tmp/tvm_kernels-* /tmp/tvm-debug-mode-tempdirs' 2>/dev/null
echo "   - 容器内 /tmp 缓存已清"

# 3) 悬空镜像 / 构建缓存
docker image prune -f >/dev/null 2>&1
docker builder prune -f >/dev/null 2>&1
echo "   - 悬空镜像/构建缓存已清"

# 4) 我们自己产生的日志
rm -f /home/mccuseradmin/pull_*.log 2>/dev/null

# 5) 激进模式：删掉厂家 training-suite 镜像（43.9 GB，评估完即可删）
if [ "$AGGR" = "--aggressive" ]; then
  docker rmi registry.mthreads.com/mcconline/training-suite:v2.2.0 >/dev/null 2>&1 && echo "   - training-suite 镜像已删（43.9 GB）"
fi

freed_after=$(df --output=avail / | tail -1 | tr -dc '0-9')
echo "== 释放 $(( (freed_after - freed_before) / 1024 / 1024 )) GB，现在可用 $(df --output=pcent / | tail -1 | tr -dc '0-9')% 已用"
