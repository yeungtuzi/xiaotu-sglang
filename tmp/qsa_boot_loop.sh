#!/bin/bash
set -uo pipefail
for i in $(seq 1 12); do
  timeout 60 python3 tools/rc.py --host --timeout 50 'docker exec sgl52run bash -c "for p in \$(ps -eo pid,args | grep sglang.launch_server | grep -v grep | awk \"{print \$1}\"); do kill -9 \$p; done" 2>/dev/null' >/dev/null 2>&1
  timeout 60 python3 tools/rc.py --host --timeout 50 'docker exec -d sgl52run bash -c "LOG=/h/probe/ds41f_2l.log bash /h/run_qsa_ds41f.sh"' >/dev/null 2>&1
  sleep 40
  log=$(timeout 60 python3 tools/rc.py --host --timeout 50 'tail -c 900 /home/mccuseradmin/s5000/probe/ds41f_2l.log 2>/dev/null | tr "\n" "|"' 2>&1)
  echo "== iter $i: $(echo "$log" | tail -c 200)"
  case "$log" in
    *"server is fired up"*|*"The server is fired up"*) echo "== SERVER UP"; break;;
    *"Loading weights"*|*"load weights"*) echo "== 进入加载阶段"; sleep 60;;
  esac
  mod=$(echo "$log" | grep -oP "No module named '\\K[^']+" | head -1)
  imp=$(echo "$log" | grep -oP "cannot import name '[^']+' from '\\K[^']+" | head -1)
  pkg=""
  [ -n "$mod" ] && pkg=${mod%%.*}
  [ -z "$pkg" ] && [ -n "$imp" ] && pkg=${imp%%.*}
  [ -z "$pkg" ] && { echo "== 非缺包，停止"; break; }
  [ "$pkg" = "xgrammar" ] && { echo "   跳过 xgrammar（会破坏 tvm_ffi 兼容）"; continue; }
  echo "   安装/升级 $pkg"
  timeout 400 python3 tools/rc.py --host --timeout 380 "docker exec sgl52run bash -c 'python3.10 -m pip install -q --target /opt/py52 --no-deps --upgrade $pkg 2>&1 | tail -1'" >/dev/null 2>&1
done
