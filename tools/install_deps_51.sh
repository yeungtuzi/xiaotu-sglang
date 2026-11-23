#!/bin/bash
# 在 sgl51（MUSA 5.1 + torch 2.9.1）里补齐我们 sglang fork 的 Python 依赖：
# 反复尝试 import sglang，缺什么装什么。在宿主执行。
for i in $(seq 1 20); do
  out=$(docker exec sgl51 bash -c 'PYTHONPATH=/home/mccuseradmin/s5000/sgl-musa-0516/python python3 -c "import sglang.launch_server;print(\"IMPORT_OK\")"' 2>&1 | tail -3)
  if echo "$out" | grep -q IMPORT_OK; then echo "导入成功（第 $i 轮）"; exit 0; fi
  mod=$(echo "$out" | sed -n "s/.*No module named '\([^']*\)'.*/\1/p" | head -1)
  if [ -z "$mod" ]; then echo "遇到非缺包错误："; echo "$out" | tail -5; exit 1; fi
  pkg=${mod%%.*}
  echo "[$i] 缺 $mod -> 安装 $pkg"
  docker exec sgl51 bash -c "python3 -m pip install -q $pkg" 2>&1 | grep -vE 'notice|WARNING' | tail -2
done
echo "达到最大轮数仍未成功"
exit 1
