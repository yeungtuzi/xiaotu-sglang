#!/bin/bash
# PF_PIPE 干净 A/B（同进程热切换）：先热身 2 次，再 PF=0 / PF=1 交替各 2 次
LOG=/h/probe/pf_ab3.log; : > "$LOG"
cd /h
h() { curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:31010/health; }
for i in $(seq 1 150); do [ "$(h)" = "200" ] && break; sleep 10; done
echo "startup h=$(h)" >> "$LOG"
b() { PYTHONPATH=/opt/py52 timeout 500 python3.10 -u bench_prefill.py --ids /h/ids_200k.json \
        --len 8192 --port 31010 --repeat 1 2>&1 | tail -1; }
setcfg() { printf "GPU_PREFILL_CHUNK=64\nMOE_FP8=1\nBMM_CHUNK=64\nSPLIT_FAST=0\n%s\n" "$1" > /h/probe/xts_env; }
setcfg "PF_PIPE=0"
echo "== warm1" >> "$LOG"; b >> "$LOG"
echo "== warm2" >> "$LOG"; b >> "$LOG"
for cfg in "PF_PIPE=0" "PF_PIPE=1" "PF_PIPE=0" "PF_PIPE=1"; do
  setcfg "$cfg"; echo "== $cfg" >> "$LOG"; b >> "$LOG"; echo "   h=$(h)" >> "$LOG"
  grep -a "pf_pipe=1" /h/probe/ds41f_pf1.log | tail -1 | cut -c1-110 >> "$LOG"
  [ "$(h)" = "200" ] || { echo "   crash" >> "$LOG"; break; }
done
setcfg "PF_PIPE=0"; echo done >> "$LOG"
