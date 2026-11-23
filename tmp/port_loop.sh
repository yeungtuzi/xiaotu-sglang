#!/bin/bash
# 迭代补齐上游 DSv4.1 依赖：跑 probe → 解析缺失模块 → 从上游补文件 → 再跑
set -uo pipefail
UP=/root/lvllm/repos/sglang-src/python/sglang
LIST=/root/lvllm/repos/xiaotu-sglang/tmp/port_files.txt
for i in $(seq 1 18); do
  out=$(timeout 300 python3 tools/rc.py --host --timeout 280 'docker exec sgl52run bash -c "export PYTHONPATH=/opt/py52:/h/sgl-musa-0516/python; export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib; timeout 260 python3.10 /h/ds41f_meta_probe.py 2>&1 | tail -6"' 2>&1)
  echo "== iter $i"; echo "$out" | tail -3
  case "$out" in
    *"模型参数张量数"*) echo "== PROBE OK"; break;;
  esac
  mod=$(echo "$out" | grep -oP "No module named '\K[^']+" | head -1)
  if [ -z "$mod" ]; then
    # 也处理 "cannot import name 'X' from 'sglang...'"
    mod=$(echo "$out" | grep -oP "cannot import name '[^']+' from '\K[^']+" | head -1)
  fi
  [ -z "$mod" ] && { echo "== 非缺模块错误，停止"; break; }
  rel=${mod#sglang.}
  for cand in "$UP/${rel//.//}.py" "$UP/${rel//.//}/__init__.py"; do
    if [ -f "$cand" ]; then
      r=$(python3 -c "import os,sys;print(os.path.relpath('$cand','$UP'))")
      grep -qxF "$r" "$LIST" 2>/dev/null || echo "$r" >> "$LIST"
      echo "   + $r"
      break
    fi
  done
  # 重新打包并应用
  python3 - <<'PY'
import os, tarfile
UP="/root/lvllm/repos/sglang-src/python/sglang"
files=[l.strip() for l in open("/root/lvllm/repos/xiaotu-sglang/tmp/port_files.txt") if l.strip()]
with tarfile.open("/root/lvllm/repos/xiaotu-sglang/tmp/ds41_port/extra.tgz","w:gz") as tf:
    for f in files:
        p=os.path.join(UP,f)
        if os.path.exists(p): tf.add(p, arcname="sglang/"+f)
print("extra tar:", len(files), "files")
PY
  timeout 120 python3 tools/put.py tmp/ds41_port/extra.tgz /home/mccuseradmin/s5000/ds41_port.tgz >/dev/null
  timeout 200 python3 tools/rc.py --host --timeout 180 'docker exec sgl52run bash -c "bash /h/apply_port.sh 2>&1 | tail -1"' >/dev/null 2>&1
done
