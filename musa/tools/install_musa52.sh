#!/bin/bash
# 并行安装 MUSA SDK 5.2.0 到 /home/mccuseradmin/s5000/musa-5.2.0（**不动 /usr/local/musa**）。
# 用法：bash tools/install_musa52.sh /path/to/MUSA_SDK_5.2.0.zip|.tar.gz  [--debs /path/to/debdir]
# 前提：磁盘（/home 有 436 GB 可用）、驱动 5.2.0 已装、IOMMU 已关（本机均满足）
set -euo pipefail

PREFIX=${MUSA52_PREFIX:-/home/mccuseradmin/s5000/musa-5.2.0}
STAGE=${MUSA52_STAGE:-/home/mccuseradmin/s5000/musa52}
PKG=${1:-}
MODE=${2:-}

mkdir -p "$STAGE" "$PREFIX"

if [[ -n "$PKG" && -f "$PKG" ]]; then
  echo "== 解包 $PKG =="
  case "$PKG" in
    *.zip) (cd "$STAGE" && unzip -q -o "$PKG") ;;
    *.tar.gz|*.tgz) (cd "$STAGE" && tar -xzf "$PKG") ;;
    *.deb) dpkg -x "$PKG" "$PREFIX" ;;
    *) echo "未知包类型: $PKG" >&2; exit 1 ;;
  esac
fi

# DEB 方式：逐个 dpkg -x 到并行前缀（不注册到系统包管理器）
if [[ "$MODE" == "--debs" ]]; then
  for d in "$STAGE"/*.deb; do
    echo "== dpkg -x $(basename "$d") =="
    dpkg -x "$d" "$PREFIX"
  done
fi

# tar 方式的 toolkit：官方 install.sh 默认装到 /usr/local/musa；
# 我们改用 --prefix（若支持），否则用 DESTDIR 试装后软链
for inst in "$STAGE"/*/install.sh "$STAGE"/*/musa_toolkits_install/install.sh; do
  [[ -f "$inst" ]] || continue
  echo "== 发现安装脚本 $inst =="
  if grep -q -- "--prefix" "$inst" 2>/dev/null; then
    bash "$inst" --prefix "$PREFIX" || echo "install.sh --prefix 失败，需人工处理"
  else
    echo "该 install.sh 不支持 --prefix；请改用 DEB 方式（--debs）或人工 dpkg -x"
  fi
done

echo
echo "== 验证 =="
export LD_LIBRARY_PATH="$PREFIX/lib:$PREFIX/mudnn/lib:${LD_LIBRARY_PATH:-}"
export PATH="$PREFIX/bin:$PATH"
"$PREFIX/bin/mccl_version" 2>/dev/null | head -4 || echo "mccl_version 不可用"
ls "$PREFIX/lib/libmccl.so" 2>/dev/null || true

cat <<EOF

安装位置: $PREFIX
启用方式:
  export MUSA_INSTALL_PATH=$PREFIX
  export PATH=\$MUSA_INSTALL_PATH/bin:\$PATH
  export LD_LIBRARY_PATH=\$MUSA_INSTALL_PATH/lib:\$MUSA_INSTALL_PATH/mudnn/lib:\$LD_LIBRARY_PATH

对比基准（升级前 = 46 µs 多进程 / 13–14 µs 单进程）:
  MUSA_VISIBLE_DEVICES=1,2 python dev-docs/repro/mccl_win_lat.py
  mpirun --allow-run-as-root -np 2 -x MUSA_VISIBLE_DEVICES \\
     \$MUSA_INSTALL_PATH/../mccl_test/all_reduce_perf -b 5120 -e 5120 -g 1 -n 100
EOF
