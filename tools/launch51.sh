#!/bin/bash
# 在 sgl51（MUSA 5.1 + torch_musa 2.9.1）里启动我们的 sglang fork。
# 用法：ENVFILE=tools/envs/correct.env ENVS="QFNMX_MOE_KERNEL=1" bash tools/launch51.sh [tag]
set -uo pipefail
ulimit -c 0
TAG=${1:-sgl51}
PORT=${PORT:-31004}
LOG=${LOG:-/home/mccuseradmin/s5000/probe/${TAG}.log}
ENVFILE=${ENVFILE:-tools/envs/correct.env}
MODEL=${MODEL:-/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4}
MEMFRAC=${MEMFRAC:-0.78}
EXTRA=${EXTRA:-}

ENV_ARGS=""
if [ -f "$ENVFILE" ]; then
  while IFS='=' read -r k v; do
    case "$k" in ''|'#'*) continue;; esac
    ENV_ARGS="$ENV_ARGS -e $k=$v"
  done < "$ENVFILE"
fi
for kv in ${ENVS:-}; do ENV_ARGS="$ENV_ARGS -e $kv"; done

# MUSA52=1 时切到 MUSA 5.2.0 + MCCL 2.4.0（libs 在 /home/.../musa-5.2.0）
P52=/home/mccuseradmin/s5000/musa-5.2.0
STACK_ARGS=""
if [ "${MUSA52:-0}" = "1" ]; then
  STACK_ARGS="-e MUSA_HOME=$P52/musa -e PATH=$P52/musa/bin:/usr/local/bin:/usr/bin:/bin -e LD_LIBRARY_PATH=$P52/musa/lib:$P52/lib:/usr/local/musa/lib"
fi

python3 tools/rc.py --host --timeout 60 "rm -f $LOG; docker exec -d \
  -e PYTHONPATH=/home/mccuseradmin/s5000/sgl-musa-0516/python \
  -e MUSA_VISIBLE_DEVICES=1,2 \
  -e TORCHDYNAMO_DISABLE=1 \
  -e MCCL_GRAPH_MIXING_SUPPORT=0 \
  -e MCCL_LAUNCH_RACE_FATAL=0 \
  $ENV_ARGS $STACK_ARGS \
  sgl51 bash -c 'cd /home/mccuseradmin/s5000 && python3 -u -m sglang.launch_server \
  --model-path $MODEL --trust-remote-code --tp-size 2 --host 127.0.0.1 --port $PORT \
  --mem-fraction-static $MEMFRAC --page-size 64 --disable-radix-cache \
  --mamba-radix-cache-strategy extra_buffer --chunked-prefill-size 32768 \
  --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 192 \
  --decode-log-interval 1 $EXTRA > $LOG 2>&1'; echo launched"
