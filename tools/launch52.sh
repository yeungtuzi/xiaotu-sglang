#!/bin/bash
# 在 build52（干净 MUSA5.2 + MCCL2.4 + torch2.11/post2 官方栈）里启动我们的 sglang fork
set -uo pipefail
ulimit -c 0
TAG=${1:-sgl52clean}
PORT=${PORT:-31004}
LOG=${LOG:-/h/probe/${TAG}.log}
ENVFILE=${ENVFILE:-tools/envs/correct.env}
MODEL=${MODEL:-/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4}
MEMFRAC=${MEMFRAC:-0.78}
EXTRA=${EXTRA:-}
P52=/opt/musa52

ENV_ARGS=""
if [ -f "$ENVFILE" ]; then
  while IFS='=' read -r k v; do
    case "$k" in ''|'#'*) continue;; esac
    ENV_ARGS="$ENV_ARGS -e $k=$v"
  done < "$ENVFILE"
fi
for kv in ${ENVS:-}; do ENV_ARGS="$ENV_ARGS -e $kv"; done

python3 tools/rc.py --host --timeout 60 "rm -f $LOG; docker exec -d \
  -e MUSA_HOME=$P52/musa \
  -e PATH=$P52/musa/bin:/usr/local/bin:/usr/bin:/bin \
  -e LD_LIBRARY_PATH=$P52/musa/lib:$P52/lib:$P52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib \
  -e PYTHONPATH=/opt/py52:/h/sgl-musa-0516/python \
  -e MUSA_VISIBLE_DEVICES=1,2 \
  -e TORCHDYNAMO_DISABLE=1 \
  -e MCCL_GRAPH_MIXING_SUPPORT=0 \
  -e MCCL_LAUNCH_RACE_FATAL=0 \
  $ENV_ARGS \
  build52 bash -c 'cd /h && python3.10 -u -m sglang.launch_server \
  --model-path $MODEL --trust-remote-code --tp-size 2 --host 127.0.0.1 --port $PORT \
  --mem-fraction-static $MEMFRAC --page-size 64 --disable-radix-cache \
  --mamba-radix-cache-strategy extra_buffer --chunked-prefill-size 32768 \
  --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 192 \
  --decode-log-interval 1 $EXTRA > $LOG 2>&1'; echo launched"
