#!/bin/bash
# 反复启动 sgl51 里的 sglang：缺什么装什么，直到就绪或遇到非缺包错误。
# 在宿主执行：bash boot_loop_51.sh
LOG=/home/mccuseradmin/s5000/probe/sgl51.log
launch() {
  rm -f "$LOG"
  docker exec -d \
    -e PYTHONPATH=/home/mccuseradmin/s5000/sgl-musa-0516/python \
    -e MUSA_VISIBLE_DEVICES=1,2 -e TORCHDYNAMO_DISABLE=1 -e MCCL_PROTOS=2 \
    -e MCCL_GRAPH_MIXING_SUPPORT=0 -e MCCL_LAUNCH_RACE_FATAL=0 \
    -e QFNMX_MOE_KERNEL=1 -e QFNMX_GDN_WARPS=8 -e SGLANG_MUSA_USE_JIT_ALL_REDUCE=0 \
    -e QFNMX_EXPERTS_MXFP4=1 -e MUSA_GRAPH_ARENA=1 -e MUSA_GRAPH_ALLOC=1 \
    sgl51 bash -c "cd /home/mccuseradmin/s5000 && python3 -u -m sglang.launch_server \
      --model-path /data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4 --trust-remote-code \
      --tp-size 2 --host 127.0.0.1 --port 31004 --mem-fraction-static 0.78 \
      --page-size 64 --disable-radix-cache --mamba-radix-cache-strategy extra_buffer \
      --chunked-prefill-size 32768 --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 192 \
      --decode-log-interval 1 > $LOG 2>&1"
}

for round in $(seq 1 15); do
  echo "== 第 $round 轮启动"
  launch
  for t in $(seq 1 6); do
    sleep 20
    if curl -s -m 3 http://127.0.0.1:31004/health >/dev/null 2>&1; then
      echo "== READY（第 $round 轮，$((t*20))s）"
      exit 0
    fi
    if grep -q "Traceback" "$LOG" 2>/dev/null; then break; fi
  done
  if ! grep -q "Traceback" "$LOG" 2>/dev/null; then
    echo "== 无 traceback 但未就绪，继续等待"
    continue
  fi
  mod=$(grep -oP "No module named '\K[^']+" "$LOG" | head -1)
  if [ -z "$mod" ]; then
    echo "== 非缺包错误，最后 6 行："
    tail -6 "$LOG"
    exit 1
  fi
  pkg=${mod%%.*}
  case "$pkg" in torchcodec)
    echo "== 缺 $mod，但这是不兼容的 CUDA 扩展，跳过（不应装）";
    docker exec sgl51 bash -c "python3 -m pip uninstall -y -q $pkg >/dev/null 2>&1";
    continue;;
  esac
  echo "== 缺 $mod -> 安装 $pkg"
  docker exec sgl51 bash -c "python3 -m pip install -q $pkg" 2>&1 | grep -vE 'notice|WARNING' | tail -2
done
echo "== 达到最大轮数"
exit 1
