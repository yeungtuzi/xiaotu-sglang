#!/bin/bash
# 以 sglang-musa 0.5.16 为基线跑 qfn（eager 起步，先求跑通）
P=/root/.virtualenvs/sglang-default/bin/python
PORT=${PORT:-31004}
GRAPH_BS=${GRAPH_BS:-0}
docker exec sgltest bash -c "for p in \$(ps -eo pid,args | grep -E 'sglang.launch_server' | grep -v grep | awk '{print \$1}'); do kill -9 \$p 2>/dev/null; done"
sleep 4
docker exec -d \
  -e PYTHONPATH=/home/mccuseradmin/s5000/sgl-musa-0516/python \
  -e MUSA_VISIBLE_DEVICES=1,2 \
  -e TMPDIR=/home/mccuseradmin/s5000/tmp \
  -e MCCL_GRAPH_MIXING_SUPPORT=0 \
  -e MCCL_PROTOS=2 \
  -e MCCL_LAUNCH_RACE_FATAL=0 \
  sgltest bash -c "cd /home/mccuseradmin/s5000 && $P -u -m sglang.launch_server \
  --model-path /data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4 \
  --trust-remote-code --tp-size 2 --host 127.0.0.1 --port $PORT \
  --mem-fraction-static 0.78 \
  --chunked-prefill-size 16384 --max-prefill-tokens 32768 \
  --decode-log-interval 1 \
  > /home/mccuseradmin/s5000/probe/sgl_musa0516.log 2>&1"
echo "musa0516 launched on $PORT"
