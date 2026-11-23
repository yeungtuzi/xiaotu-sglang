#!/bin/bash
# 本地运行：反复在 build52 里启动 sglang，缺什么装什么
LOG=/home/mccuseradmin/s5000/probe/sgl52loop.log
for round in $(seq 1 12); do
  echo "== 第 $round 轮"
  python3 tools/rc.py --host --timeout 60 "rm -f $LOG; docker exec -d \
    -e MUSA_HOME=/opt/musa52/musa \
    -e PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin \
    -e LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib \
    -e PYTHONPATH=/opt/py52:/h/sgl-musa-0516/python \
    -e MUSA_VISIBLE_DEVICES=1,2 -e TORCHDYNAMO_DISABLE=1 -e MCCL_PROTOS=2 \
    -e QFNMX_MOE_KERNEL=1 -e QFNMX_GDN_WARPS=8 -e SGLANG_MUSA_USE_JIT_ALL_REDUCE=0 \
    -e QFNMX_EXPERTS_MXFP4=1 -e MUSA_GRAPH_ARENA=1 -e MUSA_GRAPH_ALLOC=1 \
    build52 bash -c 'cd /h && python3.10 -u -m sglang.launch_server --model-path /data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4 --trust-remote-code --tp-size 2 --host 127.0.0.1 --port 31004 --mem-fraction-static 0.78 --page-size 64 --disable-radix-cache --mamba-radix-cache-strategy extra_buffer --chunked-prefill-size 32768 --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 192 --decode-log-interval 1 > $LOG 2>&1'"
  for t in $(seq 1 9); do
    sleep 25
    if python3 tools/rc.py --host --timeout 20 'curl -s -m 3 http://127.0.0.1:31004/health >/dev/null && echo UP' 2>/dev/null | grep -q UP; then echo "== READY（第 $round 轮）"; exit 0; fi
    if python3 tools/rc.py --host --timeout 20 "grep -c Traceback $LOG 2>/dev/null || echo 0" 2>/dev/null | grep -qv '^0$'; then break; fi
  done
  mod=$(python3 tools/rc.py --host --timeout 25 "grep -oP \"No module named '\K[^']+\" $LOG 2>/dev/null | head -1" 2>/dev/null | tr -d '\r' | head -1)
  if [ -z "$mod" ]; then
    echo "== 未就绪且非缺包，最后 6 行："
    python3 tools/rc.py --host --timeout 25 "tail -6 $LOG 2>/dev/null"
    exit 1
  fi
  pkg=${mod%%.*}
  echo "== 缺 $mod -> 装 $pkg"
  python3 tools/rc.py --host --timeout 200 "docker exec build52 bash -c 'python3.10 -m pip install -q --target /opt/py52 $pkg'" 2>&1 | tail -2
done
echo "== 达到最大轮数"; exit 1
