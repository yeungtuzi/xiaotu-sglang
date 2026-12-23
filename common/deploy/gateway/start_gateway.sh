#!/usr/bin/env bash
# start_gateway.sh —— 起/停双上游前置网关（默认 :4000，primary=:8700 DS41F，aux=:8701 GPU0 Qwen4-35B-A3B）
#
# 密钥文件（都 0600，不进仓库、不进 argv）：
#   <DIR>/upstream.key  上游主密钥（VLLM_API_KEY）
#   <DIR>/aux.key       可选，GPU0 辅助上游密钥（缺省复用 upstream.key）
#   <DIR>/master.key    管理面 key（首次自动生成）
#
# 用法： bash start_gateway.sh start|run|stop|status
set -uo pipefail
DIR="${GATEWAY_DIR:-/home/user/lvllm/gateway}"
PY="${GATEWAY_PY:-/home/user/anaconda3/envs/vllm-xiaotu-moe/bin/python}"
PY_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gateway.py"
PORT="${GATEWAY_PORT:-4000}"
PIDF="$DIR/gateway.pid"
LOG="$DIR/gateway.log"
UP="$DIR/upstream.key"
AUXK="$DIR/aux.key"
MK="$DIR/master.key"

die() { printf '[gw] ⛔ %s\n' "$1" >&2; exit "${2:-2}"; }
say() { printf '[gw] %s\n' "$*"; }

mkdir -p "$DIR" || die "无法创建 $DIR" 3
chmod 700 "$DIR" 2>/dev/null || true

_prepare_gateway_env() {
    [ -s "$UP" ] || die "缺上游密钥文件 $UP（内容 = 上游 API key）" 3
    if [ ! -s "$MK" ]; then
        ( umask 077; head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$MK" ) || die "生成 master key 失败" 4
        say "已生成管理面密钥：$MK"
    fi
    chmod 600 "$UP" "$MK" 2>/dev/null || true
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; then
        die "已在运行 pid=$(cat "$PIDF")；先 stop" 3
    fi
    if ss -ltn 2>/dev/null | grep -q ":${PORT} "; then die "端口 $PORT 已被占用" 3; fi
    UPSTREAM_API_KEY="$(tr -d '\r\n' < "$UP")"
    if [ -s "$AUXK" ]; then
        AUX_API_KEY_VAL="$(tr -d '\r\n' < "$AUXK")"
    else
        AUX_API_KEY_VAL="$UPSTREAM_API_KEY"
    fi
    MASTER="$(tr -d '\r\n' < "$MK")"
    cd "$(dirname "$PY_FILE")" || die "cd 失败" 3

    export NO_PROXY="127.0.0.1,localhost"
    export no_proxy="127.0.0.1,localhost"
    export VLLM_API_KEY="$UPSTREAM_API_KEY"
    export AUX_API_KEY="$AUX_API_KEY_VAL"
    export UPSTREAM_BASE="${UPSTREAM_BASE:-http://127.0.0.1:8700}"
    export PRIMARY_MODEL="${PRIMARY_MODEL:-DeepSeek-V4.1-Flash}"
    export PRIMARY_ALIASES="${PRIMARY_ALIASES:-deepseek-v41,ds41f,primary,heavy}"
    export AUX_UPSTREAM_BASE="${AUX_UPSTREAM_BASE:-http://127.0.0.1:8701}"
    export AUX_MODEL="${AUX_MODEL:-Qwen4-35B-A3B}"
    export AUX_ALIASES="${AUX_ALIASES:-qwen4-35b-a3b-nvfp4,qwen4-35b-a3b,qwen4,fast,compact,aux}"
    export AUX_MAX_CONTEXT_TOKENS="${AUX_MAX_CONTEXT_TOKENS:-245760}"
    export AUX_FAST_DISABLE_THINKING="${AUX_FAST_DISABLE_THINKING:-1}"
    export AUTO_DIVERT_COMPACT="${AUTO_DIVERT_COMPACT:-1}"
    export AUTO_MODE_ENABLED="${AUTO_MODE_ENABLED:-1}"
    export GATEWAY_MASTER_KEY="$MASTER"
    export GATEWAY_DB="$DIR/gateway.db"
    export GATEWAY_PORT="$PORT"
    export INJECT_STREAM_USAGE="${GATEWAY_INJECT_STREAM_USAGE:-0}"
    export GATEWAY_HOST="${GATEWAY_HOST:-0.0.0.0}"
}

case "${1:-status}" in
start)
    _prepare_gateway_env
    setsid nohup "$PY" -u gateway.py >> "$LOG" 2>&1 < /dev/null &
    sleep 3
    pid="$(ss -ltnp 2>/dev/null | sed -n "s/.*:${PORT} .*pid=\([0-9]*\).*/\1/p" | head -1)"
    [ -n "$pid" ] || die "启动失败，见 $LOG" 4
    printf '%s' "$pid" > "$PIDF"
    say "已启动 pid=$pid 端口=$PORT 日志=$LOG"
    say "管理面密钥：$MK（用 Bearer 调 /admin/**；路由开关见 /admin/routing）"
    ;;
run)
    _prepare_gateway_env
    printf '%s' "$$" > "$PIDF"
    exec "$PY" -u gateway.py >> "$LOG" 2>&1 < /dev/null
    ;;
stop)
    if [ -f "$PIDF" ]; then
        pid="$(tr -dc '0-9' < "$PIDF")"; [ -n "$pid" ] && kill "$pid" 2>/dev/null && say "已停止 pid=$pid"
        rm -f "$PIDF"
    else
        say "无 PID 文件（可能未运行）"
    fi
    ;;
status)
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; then
        say "运行中 pid=$(cat "$PIDF") 端口=$PORT"
        curl -s --noproxy '*' --max-time 4 "http://127.0.0.1:${PORT}/health"
        printf '\n'
    else
        say "未运行"
    fi
    ;;
*) die "用法：$0 start|run|stop|status" 2 ;;
esac
