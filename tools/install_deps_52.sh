#!/bin/bash
# 在 build52（干净 5.2 栈）里补齐 sglang fork 的 python 依赖：缺什么装什么
ENVV="export MUSA_HOME=/opt/musa52/musa; export PATH=/opt/musa52/musa/bin:\$PATH; export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib; export PYTHONPATH=/opt/py52:/h/sgl-musa-0516/python"
for i in $(seq 1 20); do
  out=$(docker exec build52 bash -c "$ENVV; python3.10 -c 'import sglang.launch_server;print(\"IMPORT_OK\")'" 2>&1 | tail -3)
  if echo "$out" | grep -q IMPORT_OK; then echo "导入成功（第 $i 轮）"; exit 0; fi
  mod=$(echo "$out" | sed -n "s/.*No module named '\([^']*\)'.*/\1/p" | head -1)
  if [ -z "$mod" ]; then echo "遇到非缺包错误："; echo "$out" | tail -5; exit 1; fi
  pkg=${mod%%.*}
  echo "[$i] 缺 $mod -> 安装 $pkg"
  docker exec build52 bash -c "python3.10 -m pip install -q --target /opt/py52 $pkg" 2>&1 | grep -vE 'notice|WARNING|Target directory' | tail -2
done
echo "达到最大轮数"; exit 1
