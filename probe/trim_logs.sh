#!/bin/bash
# 只清理本项目自己的日志/trace：保留最近 5 个 .log，删除 3 天前的 trace
set -u
cd /home/mccuseradmin/s5000/probe 2>/dev/null || exit 0
ls -t sgl_*.log 2>/dev/null | tail -n +6 | xargs -r rm -f
find /home/mccuseradmin/s5000/probe/traces -type f -mtime +3 -delete 2>/dev/null
find /home/mccuseradmin/tmp -type f -mtime +1 -delete 2>/dev/null
echo "[trim] 完成；probe 目录: $(du -sh /home/mccuseradmin/s5000/probe 2>/dev/null | cut -f1)"
df -h / | tail -1
