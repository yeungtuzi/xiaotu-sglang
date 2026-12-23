#!/bin/bash
# 图捕获臂：arena 垫片 + hc_mix Triton + 关 custom AR + 限制 bucket 数
docker exec sgltest bash -c 'for p in $(ps -eo pid,args | grep -E "sglang::sched|sglang.launch_server" | grep -v grep | awk "{print \$1}"); do kill -9 $p 2>/dev/null; done'
sleep 6
P=/root/.virtualenvs/sglang-default/bin/python
docker exec -d -e PYTHONPATH=/home/mccuseradmin/s5000/sgl_deps:/home/mccuseradmin/s5000/sglang-qsa/python \
  -e MUSA_VISIBLE_DEVICES=1,2 -e SGLANG_MXFP4_TRITON_PACKED=1 -e QFNMX_T=0 \
  -e SGLANG_MXFP4_FP8MOE=1 -e SGLANG_MXFP4_FP8MOE_MIN_TOKENS=1 -e SGLANG_MXFP4_FP8MOE_CHUNK=128 \
  -e SGLANG_MXFP4_FP8MOE_DEBUG=0 -e SGLANG_HC_MIX_TRITON=1 \
  -e MUSA_GRAPH_ARENA=1 -e MUSA_GRAPH_ARENA_MB=6144 \
  sgltest bash -c "cd /home/mccuseradmin/s5000 && $P -m sglang.launch_server \
  --model-path /data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4 \
  --trust-remote-code --tp 2 --host 127.0.0.1 --port 31000 \
  --moe-runner-backend triton --language-only \
  --cuda-graph-max-bs-decode 16 --disable-custom-all-reduce \
  --disable-radix-cache --mem-fraction-static 0.86 --max-running-requests 16 \
  > /home/mccuseradmin/s5000/probe/sgl_gx.log 2>&1"
echo "已起（图捕获臂）"; date +%H:%M:%S
