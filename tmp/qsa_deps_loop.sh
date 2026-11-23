#!/bin/bash
set -uo pipefail
for i in $(seq 1 15); do
  out=$(timeout 300 python3 tools/rc.py --host --timeout 280 'docker exec sgl52run bash -c "export PYTHONPATH=/opt/py52:/h/sglang-qsa/python; export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib; timeout 260 python3.10 /h/ds41f_qsa_probe.py 2>&1 | tail -4"' 2>&1)
  echo "== iter $i: $(echo "$out" | tail -1 | cut -c1-140)"
  case "$out" in *"参数张量"*) echo "== PROBE OK"; break;; esac
  mod=$(echo "$out" | grep -oP "No module named '\K[^']+" | head -1)
  [ -z "$mod" ] && { echo "== 非缺包错误，停止"; echo "$out" | tail -3; break; }
  pkg=${mod%%.*}
  echo "   安装 $pkg"
  timeout 300 python3 tools/rc.py --host --timeout 280 "docker exec sgl52run bash -c 'python3.10 -m pip install -q --target /opt/py52 --no-deps $pkg 2>&1 | tail -1'" >/dev/null 2>&1
done
