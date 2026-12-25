#!/usr/bin/env bash
set -euo pipefail

# Dedicated launcher for Qwen4-35B-A3B-NVFP4 auxiliary server on GPU0 (PCIe 4.0 x8, SM80).
# Runs 100% GPU-resident (with PLE pinned host table) without competing with :8700 (GPU1+GPU2, DS41F CPU MoE).
#
# Usage:
#   bash launch_a100_gpu0_aux.sh start|stop|status

CMD="${1:-status}"

BASE="${XTS_REMOTE_BASE:-$HOME/lvllm/xiaotu-sglang}"
PYTHON="${XTS_PYTHON:-$HOME/anaconda3/envs/xiaotu-sglang/bin/python}"
CONDA_LIB="${XTS_CONDA_LIB:-$HOME/anaconda3/envs/xiaotu-sglang/lib}"
MODEL_PATH="${XTS_AUX_MODEL_PATH:-/home/user/lvllm/models/Qwen4-35B-A3B-NVFP4}"
TOKENIZER_PATH="${XTS_AUX_TOKENIZER_PATH:-$MODEL_PATH}"
CHAT_TEMPLATE_PATH="${XTS_AUX_CHAT_TEMPLATE:-$MODEL_PATH/tokenizer-compat/chat_template.jinja}"
KEY_FILE="${XTS_API_KEY_FILE:-/home/user/lvllm/gateway/upstream.key}"

PORT="${XTS_AUX_PORT:-8701}"
HOST="${XTS_AUX_HOST:-127.0.0.1}"
PID_FILE="$BASE/gpu0_aux_${PORT}.pid"
LOG_FILE="$BASE/gpu0_aux_${PORT}.log"
SERVED_MODEL="${XTS_AUX_SERVED_MODEL:-Qwen4-35B-A3B}"

_check_port_free() {
    if command -v ss >/dev/null 2>&1; then
        if ss -ltn | awk "{print \$4}" | grep -qE "(:|\\])${PORT}$"; then
            return 1
        fi
    fi
    return 0
}

_do_status() {
    local pid=""
    if [ -f "$PID_FILE" ]; then
        pid="$(tr -dc "0-9" < "$PID_FILE" || true)"
    fi
    local alive="no"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        alive="yes"
    fi
    local health="down"
    health="$(curl -s --noproxy "*" --max-time 2 -o /dev/null -w "%{http_code}" "http://127.0.0.1:${PORT}/health" || true)"
    echo "[aux-gpu0] model=$SERVED_MODEL port=$PORT pid=${pid:-none} alive=$alive health=$health log=$LOG_FILE"
    [ "$alive" = "yes" ] && return 0 || return 1
}

_do_stop() {
    if [ ! -f "$PID_FILE" ]; then
        echo "[aux-gpu0] no pid file ($PID_FILE)"
        return 0
    fi
    local pid
    pid="$(tr -dc "0-9" < "$PID_FILE" || true)"
    if [ -z "$pid" ]; then
        rm -f "$PID_FILE"
        return 0
    fi
    if kill -0 "$pid" 2>/dev/null; then
        echo "[aux-gpu0] stopping pid=$pid (pgid -$pid)..."
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
        local i=0
        while [ $i -lt 30 ]; do
            if ! kill -0 "$pid" 2>/dev/null; then
                break
            fi
            sleep 0.5
            i=$((i + 1))
        done
        if kill -0 "$pid" 2>/dev/null; then
            echo "[aux-gpu0] forcing SIGKILL on pgid -$pid..."
            kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
            sleep 1
        fi
    else
        echo "[aux-gpu0] pid=$pid already exited"
    fi
    rm -f "$PID_FILE"
    echo "[aux-gpu0] stopped"
}

_do_start() {
    if [ -f "$PID_FILE" ]; then
        local old_pid
        old_pid="$(tr -dc "0-9" < "$PID_FILE" || true)"
        if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null; then
            echo "[aux-gpu0] ERROR: already running pid=$old_pid" >&2
            exit 3
        fi
        rm -f "$PID_FILE"
    fi
    if ! _check_port_free; then
        echo "[aux-gpu0] ERROR: port $PORT already in use" >&2
        exit 3
    fi
    if [ ! -x "$PYTHON" ]; then
        echo "[aux-gpu0] ERROR: missing python at $PYTHON" >&2
        exit 3
    fi
    if [ ! -s "$KEY_FILE" ]; then
        echo "[aux-gpu0] ERROR: missing upstream API key file $KEY_FILE" >&2
        exit 3
    fi

    # Strict isolation from :8700 DS41F CPU-MoE env vars and EPYC core pool
    unset XIAOTU_MOE_THREADS XIAOTU_MOE_NO_AUTO_EP XIAOTU_MOE_SPIN_IDLE_US
    unset SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT
    unset SGLANG_RAGGED_VERIFY_MODE XTS_DSPARK_ADAPTIVE_CONFIG
    export XTS_CPU_EXPERTS=0
    export XTS_COPREFILL=0
    export XTS_DSPARK=0
    export XTS_QWEN4_SM80_OPT="${XTS_QWEN4_SM80_OPT:-1}"
    export XTS_TIERED_KV="${XTS_TIERED_KV:-1}"
    export XTS_QSA_INDEXER_KV_DTYPE="${XTS_QSA_INDEXER_KV_DTYPE:-fp8_e4m3}"
    export XTS_TIERED_KV_LOGICAL_TOKENS="${XTS_TIERED_KV_LOGICAL_TOKENS:-${XTS_AUX_MAX_TOTAL_TOKENS:-8388608}}"
    export XTS_TIERED_KV_GPU_HOT_TOKENS="${XTS_TIERED_KV_GPU_HOT_TOKENS:-655360}"
    export XTS_TIERED_KV_CPU_THREADS="${XTS_TIERED_KV_CPU_THREADS:-4}"
    export XTS_TIERED_KV_COPY_CTAS="${XTS_TIERED_KV_COPY_CTAS:-4}"
    export XTS_AUX_MODEL_PATH="$MODEL_PATH"

    DEFAULT_OUTPUT_EDIT="/home/user/lvllm/models/qwen4_uncensored_edit.safetensors"
    if [ -z "${XTS_QWEN4_OUTPUT_EDIT_PATH+x}" ] && [ -f "$DEFAULT_OUTPUT_EDIT" ]; then
        export XTS_QWEN4_OUTPUT_EDIT_PATH="$DEFAULT_OUTPUT_EDIT"
    fi
    export XTS_QWEN4_OUTPUT_EDIT_SCALE="${XTS_QWEN4_OUTPUT_EDIT_SCALE:-1.0}"

    export CUDA_HOME="$BASE/cuda_home"
    export PATH="$HOME/anaconda3/envs/xiaotu-sglang/bin:$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CONDA_LIB:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export CPLUS_INCLUDE_PATH="$HOME/anaconda3/envs/xiaotu-sglang/lib/python3.12/site-packages/nvidia/cu13/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
    export PYTHONPATH="$BASE/sglang/python${PYTHONPATH:+:$PYTHONPATH}"
    export CUDA_VISIBLE_DEVICES=0
    export NO_PROXY="127.0.0.1,localhost"
    export no_proxy="127.0.0.1,localhost"

    export OMP_NUM_THREADS="${AUX_OMP_NUM_THREADS:-4}"
    export OPENBLAS_NUM_THREADS=4
    export MKL_NUM_THREADS=4
    export TORCH_NUM_THREADS=4
    export TOKENIZERS_PARALLELISM=false
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

    local api_key
    api_key="$(tr -d "\r\n" < "$KEY_FILE")"

    local -a SERVER_ARGS=(
        -m sglang.launch_server
        --model-path "$MODEL_PATH"
        --tokenizer-path "$TOKENIZER_PATH"
        --chat-template "$CHAT_TEMPLATE_PATH"
        --served-model-name "$SERVED_MODEL"
        --host "$HOST"
        --port "$PORT"
        --tp-size 1
        --trust-remote-code
        --ple-offload-embedding
        --ple-offload-backend pinned
        --mamba-ssm-dtype bfloat16
        --kv-cache-dtype "${XTS_AUX_KV_DTYPE:-fp8_e4m3}"
        --mem-fraction-static "${XTS_AUX_MEM_FRAC:-0.92}"
        --context-length "${XTS_AUX_CTX_LEN:-1048576}"
        --max-total-tokens "${XTS_AUX_MAX_TOTAL_TOKENS:-8388608}"
        --chunked-prefill-size "${XTS_AUX_CHUNK_SIZE:-4096}"
        --max-running-requests "${XTS_AUX_MAX_REQS:-8}"
        --cuda-graph-max-bs-decode "${XTS_AUX_MAX_REQS:-8}"
        --cuda-graph-backend-prefill disabled
        --mm-attention-backend "${XTS_AUX_MM_ATTN_BACKEND:-sdpa}"
        --max-mamba-cache-size "${XTS_AUX_MAX_MAMBA:-40}"
        --reasoning-parser qwen3
        --tool-call-parser qwen3_coder
        --api-key "$api_key"
    )
    if [ "${XTS_AUX_ENABLE_MTP:-1}" = "1" ]; then
        SERVER_ARGS+=(
            --speculative-algorithm NEXTN
            --speculative-num-steps "${XTS_AUX_SPEC_STEPS:-3}"
            --speculative-eagle-topk 1
            --speculative-num-draft-tokens "${XTS_AUX_SPEC_DRAFT_TOKENS:-4}"
        )
        if [ -n "${XTS_AUX_SPEC_ADAPTIVE_CFG:-}" ]; then
            SERVER_ARGS+=(
                --speculative-adaptive
                --speculative-adaptive-config "$XTS_AUX_SPEC_ADAPTIVE_CFG"
            )
        fi
    fi
    if [ "${XTS_SLEEP_ON_IDLE:-1}" = "0" ]; then
        SERVER_ARGS+=(--no-sleep-on-idle)
    else
        SERVER_ARGS+=(--sleep-on-idle)
    fi

    if [ "${XTS_CACHE_REPORT:-1}" = "0" ]; then
        SERVER_ARGS+=(--no-enable-cache-report)
    else
        SERVER_ARGS+=(--enable-cache-report)
    fi

    if [ "${XTS_DROP_CACHE_AFTER_LOAD:-1}" = "0" ]; then
        SERVER_ARGS+=(--no-weight-loader-drop-cache-after-load)
    else
        SERVER_ARGS+=(--weight-loader-drop-cache-after-load)
    fi

    echo "[aux-gpu0] launching model=$SERVED_MODEL gpu=0 port=$PORT log=$LOG_FILE"
    : > "$LOG_FILE"
    setsid nohup nice -n 5 "$PYTHON" -u "${SERVER_ARGS[@]}" >> "$LOG_FILE" 2>&1 < /dev/null &
    local pid=$!
    printf "%s\n" "$pid" > "$PID_FILE"
    sleep 2
    if ! kill -0 "$pid" 2>/dev/null; then
        echo "[aux-gpu0] ERROR: server exited immediately (pid=$pid); tail of $LOG_FILE:" >&2
        tail -n 30 "$LOG_FILE" >&2 || true
        rm -f "$PID_FILE"
        exit 4
    fi
    echo "[aux-gpu0] started pid=$pid port=$PORT"
}

case "$CMD" in
    start)  _do_start ;;
    stop)   _do_stop ;;
    status) _do_status ;;
    *)
        echo "Usage: $0 start|stop|status" >&2
        exit 2
        ;;
esac
