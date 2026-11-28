#!/bin/bash
# 稳定优先：MEMFRAC 0.40 + BMM_CHUNK 32；先热身再 A/B（PF_PIPE 0 vs 1）
LOG=/h/probe/pf_ab2.log; : > "$LOG"
cd /h
h() { curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:31010/health; }
for i in $(seq 1 150); do [ "$(h)" = "200" ] && break; sleep 10; done
echo "startup h=$(h)" >> "$LOG"
b() { PYTHONPATH=/opt/py52 timeout 500 python3.10 -u bench_prefill.py --ids /h/ids_200k.json \
        --len 8192 --port 31010 --repeat 1 2>&1 | tail -1; }
setcfg() { printf "GPU_PREFILL_CHUNK=64\nMOE_FP8=1\nBMM_CHUNK=32\nSPLIT_FAST=0\nPIN_DBG=1\n%s\n" "$1" > /h/probe/xts_env; }
setcfg "PF_PIPE=0"
echo "== warmup1" >> "$LOG"; b >> "$LOG"; echo "   h=$(h)" >> "$LOG"
echo "== warmup2" >> "$LOG"; b >> "$LOG"; echo "   h=$(h)" >> "$LOG"
for cfg in "PF_PIPE=0" "PF_PIPE=1" "PF_PIPE=0" "PF_PIPE=1"; do
  setcfg "$cfg"; echo "== $cfg h=$(h)" >> "$LOG"; b >> "$LOG"; echo "   h_after=$(h)" >> "$LOG"
  grep -a "\[phase\] T=8192" /h/probe/ds41f_pf1.log | tail -1 | cut -c1-165 >> "$LOG"
  [ "$(h)" = "200" ] || { echo "   crash, stop" >> "$LOG"; break; }
done
setcfg "PF_PIPE=0"; echo done >> "$LOG"
