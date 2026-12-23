#!/bin/bash
# 启动前磁盘健康门禁：根分区太小会让 runc 无法写 /tmp（docker exec 全线失败）
set -u
avail_kb=$(df -k / | awk 'NR==2{print $4}')
avail_mb=$((avail_kb / 1024))
echo "[preflight] 根分区可用: ${avail_mb} MB"
if [ "$avail_mb" -lt 200 ]; then
  echo "[preflight] 拒绝启动：根分区可用 < 200 MB（runc 需要 /tmp 可写）" >&2
  exit 1
fi
mkdir -p /home/mccuseradmin/tmp
export TMPDIR=/home/mccuseradmin/tmp
echo "[preflight] OK  TMPDIR=$TMPDIR"
