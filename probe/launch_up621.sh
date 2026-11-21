#!/bin/bash
# 上游 sglang 0.5.21 + relaxed 捕获补丁 + 我们的 qfn-mxfp4，tp=2
P=/root/.virtualenvs/sglang-default/bin/python
docker exec sgltest bash -c "for p in \$(ps -eo pid,args | grep -E \"sglang.launch_server|sglang::sched\" | grep -v grep | awk \"{print \\\$1}\"); do kill -9 \$p 2>/dev/null; done"
sleep 5
docker exec -d \
  -e PYTHONPATH=/home/mccuseradmin/s5000/relaxpatch:/home/mccuseradmin/s5000/sgl-0521 \
  -e MUSA_VISIBLE_DEVICES=1,2 \
  -e TMPDIR=/home/mccuseradmin/s5000/tmp \
  sgltest bash -c "cd /home/mccuseradmin/s5000 && $P -u -m sglang.launch_server \
  --model-path /data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4 \
  --trust-remote-code --tp-size 2 --host 127.0.0.1 --port 31002 \
  --mem-fraction-static 0.78 --cuda-graph-max-bs 8 \
  --page-size 1 --disable-overlap-schedule --decode-log-interval 1 \
  > /home/mccuseradmin/s5000/probe/sgl_up621.log 2>&1"
echo "up621 launched"
