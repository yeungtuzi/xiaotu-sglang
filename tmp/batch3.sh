#!/bin/bash
# 一次启动：CED(replay) + fp8 MoE 的 A/B（全部用运行时 env 文件切换，不重启）
LOG=/h/probe/batch3.log
: > "$LOG"
cd /h
for i in $(seq 1 150); do
  c=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:31010/health || true)
  [ "$c" = "200" ] && break
  sleep 10
done
[ "$c" = "200" ] || { echo "startup failed c=$c" >> "$LOG"; exit 1; }
mark() { echo "== $1 $(date +%T)" >> "$LOG"; }
bench() { PYTHONPATH=/opt/py52 timeout 1200 python3.10 -u bench_prefill.py --ids /h/ids_200k.json --len "$1" --port 31010 --repeat "$2" 2>&1 | tail -2; }

echo "ced_flag: $(grep -c 'enable-decoder-swa-bounded-replay' /proc/$(pgrep -f sglang.launch_server | head -1)/cmdline 2>/dev/null)" >> "$LOG"
echo "resolved: $(grep -a 'decoder SWA bounded replay resolved' /h/probe/ds41f_pf1.log | tail -1 | cut -c1-120)" >> "$LOG"

mark A_bf16
printf "GPU_PREFILL_CHUNK=64\nMOE_FP8=0\n" > /h/probe/xts_env
bench 8192 2 >> "$LOG"

mark B_fp8
printf "GPU_PREFILL_CHUNK=64\nMOE_FP8=1\n" > /h/probe/xts_env
bench 8192 3 >> "$LOG"
grep -a "fp8-moe" /h/probe/ds41f_pf1.log | tail -2 | cut -c1-140 >> "$LOG"

mark C_bf16_again
printf "GPU_PREFILL_CHUNK=64\nMOE_FP8=0\n" > /h/probe/xts_env
bench 8192 2 >> "$LOG"

mark D_layers
printf "GPU_PREFILL_CHUNK=64\nMOE_FP8=0\nDUMP_LAYERS=1\n" > /h/probe/xts_env
bench 8192 1 >> "$LOG"
grep -a "\[layers\]" /h/probe/ds41f_pf1.log | tail -2 | cut -c1-400 >> "$LOG"
printf "GPU_PREFILL_CHUNK=64\nMOE_FP8=0\n" > /h/probe/xts_env
mark done
