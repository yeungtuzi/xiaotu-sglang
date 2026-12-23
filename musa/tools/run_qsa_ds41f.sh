#!/bin/bash
# 在 sgl52run 里用 qsa 树跑 ds41f（可指定裁剪模型目录）
export MUSA_HOME=/opt/musa52/musa
export PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
export PYTHONPATH=/opt/py52:/h/sglang-qsa/python
export MUSA_VISIBLE_DEVICES=${MUSA_VISIBLE_DEVICES:-1}
export TORCHDYNAMO_DISABLE=1
export MCCL_PROTOS=2
export MCCL_GRAPH_MIXING_SUPPORT=0
export MCCL_LAUNCH_RACE_FATAL=0
MODEL=${MODEL:-/h/ds41f-2l}
LOG=${LOG:-/h/probe/ds41f_2l.log}
exec python3.10 -u -m sglang.launch_server \
  --model-path "$MODEL" --trust-remote-code \
  --tp-size ${TP:-1} --host 127.0.0.1 --port ${PORT:-31010} \
  --mem-fraction-static ${MEMFRAC:-0.70} --page-size 256 --disable-radix-cache \
  --disable-cuda-graph --decode-log-interval 1 ${EXTRA:-} > "$LOG" 2>&1
