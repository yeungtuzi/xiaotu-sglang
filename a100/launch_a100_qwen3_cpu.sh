#!/usr/bin/env bash
set -euo pipefail

# Single launcher for the trusted-llm-service demo ORIGIN:
#   SGLang CPU-only, Qwen3-0.6B, Ed25519 response signing enabled.
#
# Topology (ADR-019): this origin -> relay1 (A100 litellm :4000)
#                     -> relay2 (harness litellm :80) -> client verifier.
#
# Usage:
#   bash launch_a100_qwen3_cpu.sh start|stop|status
#
# Thread policy (user directive 2026-12-05): single socket, 64 threads
# (OMP/MKL/torch = 64). This is a 0.6B model; no NUMA tuning on purpose.

CMD="${1:-status}"

BASE="${BASE:-$HOME/lvllm/xiaotu-sglang}"
SGL_PY="$BASE/sglang/python"
PY="${PY:-$HOME/anaconda3/envs/xiaotu-sglang/bin/python}"
MODEL="${MODEL:-$HOME/lvllm/models/Qwen3-0.6B}"
SERVED_NAME="${SERVED_NAME:-Qwen3-0.6B}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8800}"

SIGN_DIR="${SIGN_DIR:-$HOME/lvllm/gateway/signing}"
SIGN_KEY="${SIGN_KEY:-$SIGN_DIR/origin_ed25519.pem}"
DEPLOYMENT_ID="${DEPLOYMENT_ID:-origin-qwen3-06b}"

THREADS="${THREADS:-64}"
LOG_FILE="$BASE/qwen3_origin.log"
PID_FILE="$BASE/qwen3_origin.pid"

die() {
    echo "[xts-qwen3] ERROR: $*" >&2
    exit 1
}

port_busy() {
    ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE "[:.]${PORT}\$"
}

running_pid() {
    local pid
    [ -f "$PID_FILE" ] || return 1
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [ -n "$pid" ] || return 1
    kill -0 "$pid" 2>/dev/null || return 1
    echo "$pid"
}

do_start() {
    [ -f "$PY" ]      || die "python not found: $PY"
    [ -d "$SGL_PY/sglang" ] || die "sglang source not found: $SGL_PY"
    [ -d "$MODEL" ]   || die "model not found: $MODEL"
    [ -f "$SIGN_KEY" ] || die "signing key not found: $SIGN_KEY"

    if pid="$(running_pid)"; then
        die "already running (pid $pid); use 'stop' first"
    fi
    if [ -f "$PID_FILE" ]; then
        echo "[xts-qwen3] removing stale pid file ($(cat "$PID_FILE" 2>/dev/null))"
        rm -f "$PID_FILE"
    fi
    if port_busy; then
        die "port $PORT already in use; refusing to start"
    fi

    # SGLANG_USE_CPU_ENGINE=1 is set by the ported upstream patch
    # (PR #50227) inside handle_cpu_backends, but must be exported here too:
    # is_cpu() is lru_cached and scheduler children are fork()ed, so the
    # variable has to exist in the launcher process before any fork.
    export PYTHONPATH="$SGL_PY"
    export SGLANG_USE_CPU_ENGINE=1
    export OMP_NUM_THREADS="$THREADS"
    export MKL_NUM_THREADS="$THREADS"
    export OPENBLAS_NUM_THREADS="$THREADS"
    export TORCH_NUM_THREADS="$THREADS"
    export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
    # CPU-only: keep CUDA out of the picture entirely.
    export CUDA_VISIBLE_DEVICES=""
    export no_proxy="127.0.0.1,localhost"
    export NO_PROXY="127.0.0.1,localhost"

    # v0.7 signing (ADR-020): this origin is relayed by LiteLLM, which drops
    # upstream response headers and re-serializes the body. So seal with jcs
    # hash_mode (content anchor survives re-serialization) and carry the signed
    # envelope in the body's top-level llm_signature member (the only channel
    # that survives the hop). Requires the serving_llm_signing_v07_fields patch;
    # set SIGNING_V07=0 to fall back to v0.6 (header-only, bytes sealing).
    local v07_args=()
    if [ "${SIGNING_V07:-1}" = "1" ]; then
        v07_args+=(--signing-hash-mode "${SIGNING_HASH_MODE:-jcs}" --signing-body-envelope)
    fi

    echo "[xts-qwen3] starting origin on ${HOST}:${PORT} (threads=${THREADS}) v07=${SIGNING_V07:-1} hash_mode=${SIGNING_HASH_MODE:-jcs}"
    setsid nohup "$PY" -u -m sglang.launch_server \
        --model-path "$MODEL" \
        --served-model-name "$SERVED_NAME" \
        --device cpu \
        --attention-backend torch_native \
        --host "$HOST" \
        --port "$PORT" \
        --context-length 4096 \
        --mem-fraction-static 0.5 \
        --enable-response-signing \
        --signing-key "$SIGN_KEY" \
        --signing-deployment-id "$DEPLOYMENT_ID" \
        --signing-model-id "$SERVED_NAME" \
        ${v07_args[@]+"${v07_args[@]}"} \
        >> "$LOG_FILE" 2>&1 < /dev/null &

    echo $! > "$PID_FILE"
    echo "[xts-qwen3] pid $(cat "$PID_FILE"); log: $LOG_FILE"
}

do_stop() {
    if ! pid="$(running_pid)"; then
        echo "[xts-qwen3] not running"
        rm -f "$PID_FILE"
        return 0
    fi
    echo "[xts-qwen3] stopping pid $pid (SIGTERM to process group)"
    # setsid => the pid is the process-group leader; signal the group so the
    # scheduler/tokenizer children exit too.
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
        echo "[xts-qwen3] still alive after 30s; escalating to SIGKILL on group"
        kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
    echo "[xts-qwen3] stopped"
}

do_status() {
    if pid="$(running_pid)"; then
        echo "[xts-qwen3] running pid $pid"
    else
        echo "[xts-qwen3] not running"
    fi
    if port_busy; then
        echo "[xts-qwen3] port $PORT: LISTENING"
    else
        echo "[xts-qwen3] port $PORT: free"
    fi
    if curl -sf -m 5 "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then
        echo "[xts-qwen3] health: OK"
    else
        echo "[xts-qwen3] health: not ready"
    fi
}

case "$CMD" in
    start)  do_start ;;
    stop)   do_stop ;;
    status) do_status ;;
    *) echo "usage: $0 start|stop|status" >&2; exit 2 ;;
esac
