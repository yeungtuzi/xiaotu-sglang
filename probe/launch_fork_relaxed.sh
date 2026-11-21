#!/bin/bash
# fork（sglang-qsa）+ full decode 图 + MUSA 适配补丁；环境变量可外部覆盖
P=/root/.virtualenvs/sglang-default/bin/python
FP8MOE=${FP8MOE:-0}
GRAPH_BS=${GRAPH_BS:-1}
EXTRA_ARGS=${EXTRA_ARGS:-}
docker exec sgltest bash -c "for p in \$(ps -eo pid,args | grep -E 'sglang.launch_server|sglang::sched' | grep -v grep | awk '{print \$1}'); do kill -9 \$p 2>/dev/null; done"
sleep 5
docker exec -d \
  -e PYTHONPATH=/home/mccuseradmin/s5000/relaxpatch:/home/mccuseradmin/s5000/sgl_deps:/home/mccuseradmin/s5000/sglang-qsa/python \
  -e MUSA_VISIBLE_DEVICES=1,2 \
  -e MUSA_GRAPH_ARENA=0 \
  -e MUSA_GRAPH_ALLOC=0 \
  -e TMPDIR=/home/mccuseradmin/s5000/tmp \
  -e MCCL_GRAPH_MIXING_SUPPORT=0 \
  -e MCCL_PROTOS=2 \
  -e MCCL_LAUNCH_RACE_FATAL=0 \
  -e SGLANG_MXFP4_FP8_MOE=$FP8MOE \
  sgltest bash -c "cd /home/mccuseradmin/s5000 && $P -u -m sglang.launch_server \
  --model-path /data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4 \
  --trust-remote-code --tp-size 2 --host 127.0.0.1 --port 31003 \
  --mem-fraction-static 0.78 \
  --cuda-graph-max-bs-decode $GRAPH_BS \
  --cuda-graph-backend-decode full \
  --chunked-prefill-size 16384 --max-prefill-tokens 32768 \
  --disable-overlap-schedule --decode-log-interval 1 $EXTRA_ARGS \
  > /home/mccuseradmin/s5000/probe/sgl_fork_relaxed.log 2>&1"
echo "fork+relaxed launched"
