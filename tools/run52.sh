#!/bin/bash
# 在 build52 容器内启动 sglang（干净 5.2 栈）
export MUSA_HOME=/opt/musa52/musa
export PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
export PYTHONPATH=/opt/py52:/h/sgl-musa-0516/python
export MUSA_VISIBLE_DEVICES=1,2
export TORCHDYNAMO_DISABLE=1
export MCCL_PROTOS=2
export MCCL_GRAPH_MIXING_SUPPORT=0
export MCCL_LAUNCH_RACE_FATAL=0
export QFNMX_MOE_KERNEL=1
export QFNMX_GDN_WARPS=8
export SGLANG_MUSA_USE_JIT_ALL_REDUCE=0
export QFNMX_EXPERTS_MXFP4=1
export MUSA_GRAPH_ARENA=1
export MUSA_GRAPH_ALLOC=1
[ -f /h/env52_extra.sh ] && . /h/env52_extra.sh
LOG=${LOG:-/h/probe/sgl52.log}
cd /h
exec python3.10 -u -m sglang.launch_server \
  --model-path /data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4 --trust-remote-code \
  --tp-size 2 --host 127.0.0.1 --port ${PORT:-31004} --mem-fraction-static ${MEMFRAC:-0.78} \
  --page-size 64 --disable-radix-cache --mamba-radix-cache-strategy extra_buffer \
  --chunked-prefill-size 32768 --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 192 \
  --decode-log-interval 1 ${EXTRA:-} > "$LOG" 2>&1
