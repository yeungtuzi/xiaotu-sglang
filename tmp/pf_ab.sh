#!/bin/bash
# PF_PIPE A/B（DMA 预取与计算重叠）。先做完 pinning 热身，再测。
LOG=/h/probe/pf_ab.log; : > "$LOG"
cd /h
h() { curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:31010/health; }
for i in $(seq 1 150); do [ "$(h)" = "200" ] && break; sleep 10; done
echo "startup h=$(h)" >> "$LOG"
# pinning 是后台线程，340 GB 上限需要时间；等它覆盖足够层再测，避免落到 staging 慢路径（会 OOM）
sleep 30
echo "after pin sleep h=$(h)" >> "$LOG"
b() { PYTHONPATH=/opt/py52 timeout 500 python3.10 -u bench_prefill.py --ids /h/ids_200k.json \
        --len "$1" --port 31010 --repeat "$2" 2>&1 | tail -1; }
setcfg() { printf "GPU_PREFILL_CHUNK=64\nMOE_FP8=1\nBMM_CHUNK=64\nSPLIT_FAST=0\nPIN_DBG=1\n%s\n" "$1" > /h/probe/xts_env; }

# 热身：让 pinned 权重准备完成（首轮冷启动会走 staging 慢路径）
setcfg "PF_PIPE=0"
echo "== warmup 8192" >> "$LOG"; b 8192 1 >> "$LOG"; echo "   h=$(h)" >> "$LOG"
echo "== warmup 8192 again" >> "$LOG"; b 8192 1 >> "$LOG"; echo "   h=$(h)" >> "$LOG"

for cfg in "PF_PIPE=0" "PF_PIPE=1" "PF_PIPE=0" "PF_PIPE=1"; do
  setcfg "$cfg"
  echo "== $cfg h=$(h)" >> "$LOG"
  b 8192 1 >> "$LOG"
  echo "   h_after=$(h)" >> "$LOG"
  grep -a "\[phase\] T=8192" /h/probe/ds41f_pf1.log | tail -1 | cut -c1-170 >> "$LOG"
done
setcfg "PF_PIPE=0"
echo done >> "$LOG"
