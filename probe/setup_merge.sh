#!/bin/bash
# 在容器内：复制 sglang-musa 树到持久盘，并后台 fetch 上游 sgl-project/sglang
set -u
SRC=/sgl-workspace/sglang
DST=/home/mccuseradmin/s5000/sgl-merged
mkdir -p "$DST"
cp -a "$SRC"/. "$DST"/ 2>/dev/null
cd "$DST" || exit 1
echo "== remotes:"; git remote -v | head -2
echo "== size:"; du -sh . | tail -1
nohup git fetch --depth=1 https://github.com/sgl-project/sglang.git main > /home/mccuseradmin/s5000/tmp/fetch.log 2>&1 &
echo "fetch started"
