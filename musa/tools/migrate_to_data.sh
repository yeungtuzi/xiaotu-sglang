#!/bin/bash
# 把 /home 下的大件迁到 /data 上的工作目录，并在原位置留符号链接（脚本路径不变）。
# 用法：bash tools/migrate_to_data.sh /data/xiaotu-sglang [--dry-run]
set -euo pipefail

TARGET=${1:?用法: $0 <目标目录> [--dry-run]}
DRY=${2:-}
SRC_ROOT=/home/mccuseradmin/s5000

# 要迁的大件（相对 $SRC_ROOT）
ITEMS=(
  "musa52/MUSA_SDK_5.2.0_CC3.1_DEB.zip"
  "musa52/sdk"
  "musa-5.2.0"
  "transfer"
)

echo "== 目标: $TARGET"
mkdir -p "$TARGET"
if ! touch "$TARGET/.wtest" 2>/dev/null; then
  echo "!! 目标不可写（若是 /data，请先让宿主把数据盘以 rw 挂进容器）" >&2
  exit 1
fi
rm -f "$TARGET/.wtest"

avail_gb=$(df -BG --output=avail "$TARGET" | tail -1 | tr -dc '0-9')
need_gb=0
for it in "${ITEMS[@]}"; do
  [ -e "$SRC_ROOT/$it" ] || continue
  need_gb=$((need_gb + $(du -sBG "$SRC_ROOT/$it" | cut -f1 | tr -dc '0-9')))
done
echo "== 需要 ${need_gb} GB，目标可用 ${avail_gb} GB"
[ "$avail_gb" -ge "$need_gb" ] || { echo "!! 空间不足" >&2; exit 1; }

for it in "${ITEMS[@]}"; do
  src="$SRC_ROOT/$it"
  dst="$TARGET/$it"
  [ -e "$src" ] || { echo "-- 跳过（不存在）$it"; continue; }
  [ -L "$src" ] && { echo "-- 已是符号链接，跳过 $it"; continue; }
  echo "== 迁移 $it"
  if [ "$DRY" = "--dry-run" ]; then
    echo "   [dry-run] rsync -a $src/ $dst/ && rm -rf $src && ln -s $dst $src"
    continue
  fi
  mkdir -p "$(dirname "$dst")"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a "$src" "$(dirname "$dst")/" >/dev/null
  else
    cp -a "$src" "$(dirname "$dst")/"
  fi
  s1=$(du -sb "$src" | cut -f1); s2=$(du -sb "$dst" | cut -f1)
  if [ "$s1" != "$s2" ]; then echo "!! 大小不一致 $s1 vs $s2，保留源文件" >&2; continue; fi
  rm -rf "$src"
  ln -s "$dst" "$src"
  echo "   ok: $dst（$((s2/1024/1024)) MB），已留符号链接"
done
echo "== 完成；原路径仍是可用符号链接"
