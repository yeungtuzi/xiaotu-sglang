#!/usr/bin/env bash
set -euo pipefail

# Single launcher for SGLang DeepSeek-V4.1-Flash on A100 SM80.
# Usage:
#   bash launch_a100_ds41f.sh start|stop|status [--mode smoke|prod]

CMD="${1:-status}"
if [ $# -ge 1 ]; then
    shift
fi

MODE="prod"
EXTRA_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --mode)
            MODE="${2:-}"
            shift 2
            ;;
        --mode=*)
            MODE="${1#*=}"
            shift
            ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

case "$MODE" in
    smoke|prod) ;;
    *)
        echo "[xts] ERROR: --mode must be smoke or prod (got '$MODE')" >&2
        exit 2
        ;;
esac

BASE="${XTS_REMOTE_BASE:-$HOME/lvllm/xiaotu-sglang}"
PYTHON="${XTS_PYTHON:-$HOME/anaconda3/envs/xiaotu-sglang/bin/python}"
CONDA_LIB="${XTS_CONDA_LIB:-$HOME/anaconda3/envs/xiaotu-sglang/lib}"
MODEL_PATH="${XTS_MODEL_PATH:-/home/user/lvllm/models/DeepSeek-V4.1-Flash-1214}"
KEY_FILE="${XTS_API_KEY_FILE:-/home/user/lvllm/gateway/upstream.key}"

if [ "$MODE" = "smoke" ]; then
    PORT="${XTS_SMOKE_PORT:-18700}"
    PID_FILE="$BASE/run_smoke.pid"
    LOG_FILE="$BASE/smoke_${PORT}.log"
    GPU_DEVS="0"
    TP_SIZE=1
else
    PORT="${XTS_PROD_PORT:-8700}"
    PID_FILE="$BASE/run_prod.pid"
    LOG_FILE="$BASE/prod_${PORT}.log"
    GPU_DEVS="1,2"
    TP_SIZE=2
fi

_check_port_free() {
    if command -v ss >/dev/null 2>&1; then
        if ss -ltn | awk '{print $4}' | grep -qE "(:|\\])${PORT}$"; then
            return 1
        fi
    fi
    return 0
}

_do_status() {
    local pid=""
    if [ -f "$PID_FILE" ]; then
        pid="$(tr -dc '0-9' < "$PID_FILE" || true)"
    fi
    local alive="no"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        alive="yes"
    fi
    local health="down"
    health="$(curl -s --noproxy '*' --max-time 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/health" || true)"
    echo "[xts] mode=$MODE port=$PORT pid=${pid:-none} alive=$alive health=$health log=$LOG_FILE"
    [ "$alive" = "yes" ] && return 0 || return 1
}

_do_stop() {
    if [ ! -f "$PID_FILE" ]; then
        echo "[xts] mode=$MODE: no pid file ($PID_FILE)"
        return 0
    fi
    local pid
    pid="$(tr -dc '0-9' < "$PID_FILE" || true)"
    if [ -z "$pid" ]; then
        rm -f "$PID_FILE"
        return 0
    fi
    if kill -0 "$pid" 2>/dev/null; then
        echo "[xts] stopping mode=$MODE pid=$pid (pgid -$pid)..."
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
            echo "[xts] forcing SIGKILL on verified pgid -$pid..."
            kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
            sleep 1
        fi
    else
        echo "[xts] mode=$MODE pid=$pid already exited"
    fi
    rm -f "$PID_FILE"
    echo "[xts] mode=$MODE stopped"
}

_do_start() {
    if [ -f "$PID_FILE" ]; then
        local old_pid
        old_pid="$(tr -dc '0-9' < "$PID_FILE" || true)"
        if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null; then
            echo "[xts] ERROR: mode=$MODE already running pid=$old_pid" >&2
            exit 3
        fi
        rm -f "$PID_FILE"
    fi
    if ! _check_port_free; then
        echo "[xts] ERROR: port $PORT already in use" >&2
        exit 3
    fi
    if [ ! -x "$PYTHON" ]; then
        echo "[xts] ERROR: missing python at $PYTHON" >&2
        exit 3
    fi

    export CUDA_HOME="$BASE/cuda_home"
    export PATH="$HOME/anaconda3/envs/xiaotu-sglang/bin:$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CONDA_LIB:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export CPLUS_INCLUDE_PATH="$HOME/anaconda3/envs/xiaotu-sglang/lib/python3.12/site-packages/nvidia/cu13/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
    export PYTHONPATH="$BASE/xiaotu_moe_zen4:$BASE/sglang/python${PYTHONPATH:+:$PYTHONPATH}"
    export CUDA_VISIBLE_DEVICES="$GPU_DEVS"
    export NO_PROXY="127.0.0.1,localhost"
    export no_proxy="127.0.0.1,localhost"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

    # Native A100 SM80 hybrid runtime configuration (strict 4-bit MXFP4 + Tile-Ring)
    export XTS_CPU_EXPERTS=1
    if [ "$MODE" = "smoke" ]; then
        export XTS_TILE_E="${XTS_SMOKE_TILE_E:-${XTS_TILE_E:-24}}"
        export XTS_HOT_EXPERTS_BUDGET_GB="${XTS_SMOKE_HOT_BUDGET_GB:-0}"
    else
        export XTS_TILE_E="${XTS_TILE_E:-48}"
        export XTS_HOT_EXPERTS_BUDGET_GB="${XTS_HOT_EXPERTS_BUDGET_GB:-auto}"
    fi
    export XTS_GPU_PREFILL_MIN_TOKENS="${XTS_GPU_PREFILL_MIN_TOKENS:-64}"
    export XTS_SM80_MXFP4_KERNEL="${XTS_SM80_MXFP4_KERNEL:-cuda}"
    export XTS_COPREFILL="${XTS_COPREFILL:-1}"
    export XTS_CPU_INT8_ACTIVATION="${XTS_CPU_INT8_ACTIVATION:-1}"
    export XTS_RELEASE_SOURCE="${XTS_RELEASE_SOURCE:-1}"
    export XTS_DSPARK="${XTS_DSPARK:-1}"
    export XTS_HOT_MTP_GPU="${XTS_HOT_MTP_GPU:-1}"
    export XTS_MEM_FRAC="${XTS_MEM_FRAC:-0.83}"
    export XTS_KV_TARGET_TOKENS="${XTS_KV_TARGET_TOKENS:-1048576}"
    export XTS_KV_FIXED_RESERVE_GB="${XTS_KV_FIXED_RESERVE_GB:-0.55}"
    export XTS_TIERED_KV="${XTS_TIERED_KV:-1}"
    export XTS_TIERED_KV_LOGICAL_TOKENS="${XTS_TIERED_KV_LOGICAL_TOKENS:-4194304}"
    export XTS_TIERED_KV_GPU_HOT_TOKENS="${XTS_TIERED_KV_GPU_HOT_TOKENS:-131072}"
    export XTS_TIERED_KV_CPU_THREADS="${XTS_TIERED_KV_CPU_THREADS:-16}"
    export XTS_TIERED_KV_COPY_CTAS="${XTS_TIERED_KV_COPY_CTAS:-4}"
    export XTS_DSV4_PREFILL_TRIM_WORKSPACE="${XTS_DSV4_PREFILL_TRIM_WORKSPACE:-1}"
    export XTS_HOT_EXPERTS_MAX_SLOTS="${XTS_HOT_EXPERTS_MAX_SLOTS:-1849}"
    export XTS_HOT_REFRESH_INTERVAL="${XTS_HOT_REFRESH_INTERVAL:-200}"
    export XTS_HOT_DECODE_POLL_STEPS="${XTS_HOT_DECODE_POLL_STEPS:-8}"
    export XTS_HOT_PREWARM="${XTS_HOT_PREWARM:-1}"
    DEFAULT_HOT_SEED="/home/user/lvllm/tmp/pin_1214/expert_pin_freq_1214.bin"
    if [ ! -s "$DEFAULT_HOT_SEED" ]; then
        DEFAULT_HOT_SEED="/home/user/lvllm/tmp/pin_1017/expert_pin_freq_merged_20261125.bin"
    fi
    export XTS_HOT_SEED_TABLE="${XTS_HOT_SEED_TABLE:-$DEFAULT_HOT_SEED}"
    export XTS_HOT_DUMP_SEED_PATH="${XTS_HOT_DUMP_SEED_PATH:-/home/user/lvllm/tmp/pin_1214/expert_pin_freq_1214.bin}"
    export XIAOTU_MOE_NO_AUTO_EP=1
    export XIAOTU_MOE_THREADS="${XIAOTU_MOE_THREADS:-95}"
    export XIAOTU_MOE_SPIN_IDLE_US="${XIAOTU_MOE_SPIN_IDLE_US:-2000}"
    export XIAOTU_MOE_SHARD_HUGEPAGE="${XIAOTU_MOE_SHARD_HUGEPAGE:-0}"

    # Output-side rank-2 edit (OpenUncensored)
    DEFAULT_OUTPUT_EDIT="${MODEL_PATH%/}.edit.safetensors"
    if [ "${XTS_DS41F_OUTPUT_EDIT_DISABLE:-0}" != "1" ] && [ -z "${XTS_DS41F_OUTPUT_EDIT_PATH+x}" ] && [ -f "$DEFAULT_OUTPUT_EDIT" ]; then
        export XTS_DS41F_OUTPUT_EDIT_PATH="$DEFAULT_OUTPUT_EDIT"
    fi
    export XTS_DS41F_OUTPUT_EDIT_SCALE="${XTS_DS41F_OUTPUT_EDIT_SCALE:-1.0}"
    export XTS_DS41F_OUTPUT_EDIT_DISABLE="${XTS_DS41F_OUTPUT_EDIT_DISABLE:-0}"

    # SM80 DeepSeek-V4.1 host Engram table + no DeepGEMM/SM90 paths
    export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE="${SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE:-1}"
    export SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT="${XTS_ENGRAM_LAYOUT:-per_rank}"
    export XTS_ENGRAM_FAST_LOAD="${XTS_ENGRAM_FAST_LOAD:-1}"
    export XTS_ENGRAM_FAST_LOAD_THREADS="${XTS_ENGRAM_FAST_LOAD_THREADS:-4}"
    export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0
    export SGLANG_FP8_PAGED_MQA_LOGITS_TORCH="${SGLANG_FP8_PAGED_MQA_LOGITS_TORCH:-1}"
    export SGLANG_DSV41_TORCH_PREFILL_INDEXER="${SGLANG_DSV41_TORCH_PREFILL_INDEXER:-1}"
    export SGLANG_OPT_DSV4_NONPAGED_INDEXER="${SGLANG_OPT_DSV4_NONPAGED_INDEXER:-0}"
    export SGLANG_OPT_USE_TILELANG_MHC_PRE="${SGLANG_OPT_USE_TILELANG_MHC_PRE:-1}"
    export SGLANG_OPT_USE_TILELANG_MHC_POST="${SGLANG_OPT_USE_TILELANG_MHC_POST:-1}"
    export SGLANG_OPT_USE_FLASHINFER_MHC="${SGLANG_OPT_USE_FLASHINFER_MHC:-0}"
    if [ "$MODE" = "prod" ] && [ "${XTS_DSPARK:-1}" = "1" ]; then
        export SGLANG_RAGGED_VERIFY_MODE="${SGLANG_RAGGED_VERIFY_MODE:-compact}"
        export XTS_DSPARK_TRUNCATE="${XTS_DSPARK_TRUNCATE:-0.25}"
        export XTS_DSPARK_DINKELBACH="${XTS_DSPARK_DINKELBACH:-0}"
        export XTS_DSPARK_RECALL="${XTS_DSPARK_RECALL:-1}"
        export XTS_DSPARK_RECALL_STOCHASTIC_ALPHA="${XTS_DSPARK_RECALL_STOCHASTIC_ALPHA:-0.75}"
        export XTS_DSPARK_SUPERBLOCK="${XTS_DSPARK_SUPERBLOCK:-1}"
        export XTS_DSPARK_DRAFT_LMHEAD_FP4="${XTS_DSPARK_DRAFT_LMHEAD_FP4:-0}"
        export XTS_DSPARK_DRAFT_LMHEAD_FP4_4OVER6="${XTS_DSPARK_DRAFT_LMHEAD_FP4_4OVER6:-mse}"
        export XTS_DSPARK_ADAPTIVE_CONFIG="${XTS_DSPARK_ADAPTIVE_CONFIG:-$BASE/a100/ds41f_a100_adaptive_dspark.json}"
    fi

    local -a SERVER_ARGS=(
        -m sglang.launch_server
        --model-path "$MODEL_PATH"
        --served-model-name DeepSeek-V4.1-Flash
        --host 0.0.0.0
        --port "$PORT"
        --tp-size "$TP_SIZE"
        --trust-remote-code
        --cuda-graph-backend-prefill disabled
        --enable-decoder-swa-bounded-replay
        --reasoning-parser deepseek-v41
        --tool-call-parser deepseekv41
    )

    if [ "$MODE" = "smoke" ]; then
        SERVER_ARGS+=(
            --context-length "${XTS_SMOKE_CTX_LEN:-65536}"
            --max-running-requests "${XTS_SMOKE_MAX_REQS:-4}"
            --swa-prefix-tails "${XTS_SMOKE_SWA_TAILS:-1}"
            --mem-fraction-static "${XTS_SMOKE_MEM_FRAC:-0.84}"
            --cuda-graph-max-bs-decode "${XTS_SMOKE_CG_MAX_BS:-8}"
        )
    else
        if [ ! -s "$KEY_FILE" ]; then
            echo "[xts] ERROR: missing upstream API key file $KEY_FILE" >&2
            exit 3
        fi
        local api_key
        api_key="$(tr -d '\r\n' < "$KEY_FILE")"
        SERVER_ARGS+=(
            --context-length "${XTS_CTX_LEN:-1048576}"
            --max-running-requests "${XTS_MAX_RUNNING_REQS:-16}"
            --swa-prefix-tails "${XTS_SWA_PREFIX_TAILS:-2}"
            --chunked-prefill-size "${XTS_CHUNKED_PREFILL_SIZE:-8192}"
            --disable-custom-all-reduce
            --mem-fraction-static "${XTS_MEM_FRAC:-0.83}"
            --cuda-graph-max-bs-decode "${XTS_CG_MAX_BS:-16}"
            --api-key "$api_key"
        )
        if [ "${XTS_TIERED_KV:-1}" = "1" ]; then
            SERVER_ARGS+=(--max-total-tokens "${XTS_TIERED_KV_LOGICAL_TOKENS:-4194304}")
        fi
        if [ "${XTS_PREFILL_DECODE_INTERVAL:-16}" -gt 0 ] 2>/dev/null; then
            SERVER_ARGS+=(--prefill-decode-interval "${XTS_PREFILL_DECODE_INTERVAL:-16}")
        fi
        if [ "${XTS_DSPARK:-1}" = "1" ]; then
            SERVER_ARGS+=(
                --speculative-algorithm DSPARK
                --speculative-dspark-block-size "${XTS_DSPARK_BLOCK_SIZE:-5}"
            )
            if [ -n "${XTS_DSPARK_SPS_TABLE:-}" ] && [ -f "${XTS_DSPARK_SPS_TABLE}" ]; then
                SERVER_ARGS+=(--speculative-dspark-sps-table-path "${XTS_DSPARK_SPS_TABLE}")
            fi
        fi
    fi

    if [ "${XTS_SLEEP_ON_IDLE:-1}" = "0" ]; then
        SERVER_ARGS+=(--no-sleep-on-idle)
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

    if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
        SERVER_ARGS+=("${EXTRA_ARGS[@]}")
    fi

    echo "[xts] launching mode=$MODE gpu=$GPU_DEVS tp=$TP_SIZE port=$PORT threads=$XIAOTU_MOE_THREADS tile_e=$XTS_TILE_E log=$LOG_FILE"
    : > "$LOG_FILE"
    setsid nohup "$PYTHON" -u "${SERVER_ARGS[@]}" >> "$LOG_FILE" 2>&1 < /dev/null &
    local pid=$!
    printf '%s\n' "$pid" > "$PID_FILE"
    sleep 2
    if ! kill -0 "$pid" 2>/dev/null; then
        echo "[xts] ERROR: server exited immediately (pid=$pid); tail of $LOG_FILE:" >&2
        tail -n 30 "$LOG_FILE" >&2 || true
        rm -f "$PID_FILE"
        exit 4
    fi
    echo "[xts] started mode=$MODE pid=$pid port=$PORT"
}

case "$CMD" in
    start) _do_start ;;
    stop) _do_stop ;;
    status) _do_status ;;
    *)
        echo "Usage: $0 start|stop|status [--mode smoke|prod]" >&2
        exit 2
        ;;
esac
