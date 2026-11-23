#!/bin/bash
# launch.sh —— 启动 sglang 服务（复用持久 daemon 会话，不新建 SSH）
#
# 用法：
#   tools/launch.sh <logname> [额外的 launch_server 参数...]
# 环境变量：
#   ENVS  传给容器的 -e 列表，如 ENVS="QFNMX_CAUSAL_DUMP=1 QFNMX_HC_TRITON=0"
#   PORT  默认 31004；MEMFRAC 默认 0.78；MODEL 可覆盖
# 说明：
#   - 只按**列出的 PID**停止旧进程（禁止 pkill -f）
#   - 启动是异步的（docker exec -d），就绪用 tools/wait_ready.sh 轮询
set -uo pipefail
ulimit -c 0   # 禁止 core dump：崩溃时不要生成几十 GB 的 apport 转储（2026-11-23 事故）
cd "$(dirname "$0")/.."

LOGNAME=${1:-run}
shift || true
PORT=${PORT:-31004}
MEMFRAC=${MEMFRAC:-0.78}
MODEL=${MODEL:-/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4}
PY=/root/.virtualenvs/sglang-default/bin/python
LOG=/home/mccuseradmin/s5000/probe/${LOGNAME}.log

if [ -n "${ENVFILE:-}" ]; then
  ENVS="$(grep -v '^#' "$ENVFILE" | grep -v '^$' | tr '\n' ' ') ${ENVS:-}"
fi
ENV_ARGS=""
for kv in ${ENVS:-}; do ENV_ARGS="$ENV_ARGS -e $kv"; done

echo "== 停止旧进程（容器内 root 身份，按 PID 列出后 kill）=="
# 注意：宿主机用户 mccuseradmin 无权杀容器内 root 进程，必须在容器内 kill
python3 tools/rc.py --timeout 60 "for p in \$(ps -eo pid,args | grep -E 'sglang\.launch_server' | grep -v grep | awk '{print \$1}'); do echo stop \$p; kill -9 \$p; done; sleep 3; echo left=\$(ps -eo pid,args | grep -E 'sglang\.launch_server' | grep -v grep | wc -l)"

echo "== 启动（log=$LOG）=="
python3 tools/rc.py --host --timeout 60 "rm -f $LOG; docker exec -d \
  -e PYTHONPATH=/home/mccuseradmin/s5000/sgl-musa-0516/python \
  -e MUSA_VISIBLE_DEVICES=1,2 \
  -e TMPDIR=/home/mccuseradmin/s5000/tmp \
  -e MCCL_GRAPH_MIXING_SUPPORT=0 \
  -e MCCL_PROTOS=2 \
  -e MCCL_LAUNCH_RACE_FATAL=0 \
  $ENV_ARGS \
  sgltest bash -c 'cd /home/mccuseradmin/s5000 && $PY -u -m sglang.launch_server \
  --model-path $MODEL --trust-remote-code --tp-size 2 --host 127.0.0.1 --port $PORT \
  --mem-fraction-static $MEMFRAC --chunked-prefill-size 16384 --max-prefill-tokens 32768 \
  --decode-log-interval 1 $* > $LOG 2>&1'; echo launched"
