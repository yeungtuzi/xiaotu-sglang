#!/usr/bin/env bash
set -euo pipefail

# Foreground PID-1 entrypoint for xiaotu-sglang CUDA (A100 SM80) runtime container.
# Modes:
#   ds41f [extra args...]    Launch DeepSeek-V4.1-Flash-1214 TP=2 hybrid (:8700 defaults)
#                            Pass --dry-run-args to print resolved env + argv and exit 0.
#   qwen4 [extra args...]    Launch Qwen4-35B-A3B-NVFP4 TP=1 GPU-resident (:8701 defaults)
#   -<flag> ... / (empty)    Exec python -u -m sglang.launch_server "$@"
#   <cmd> ...                Exec arbitrary command

BASE="${XTS_REMOTE_BASE:-/home/user/lvllm/xiaotu-sglang}"
PYTHON="${XTS_PYTHON:-/home/user/anaconda3/envs/xiaotu-sglang/bin/python}"

_has_arg() {
    local needle="$1"
    shift
    local a
    for a in "$@"; do
        if [ "$a" = "$needle" ] || [[ "$a" == "${needle}="* ]]; then
            return 0
        fi
    done
    return 1
}

_print_dry_run() {
    local mode="$1"
    shift
    echo "MODE=$mode"
    env | grep -E '^(XTS_|XIAOTU_MOE_|SGLANG_|CUDA_HOME=|CUDA_VISIBLE_DEVICES=|LD_LIBRARY_PATH=|CPLUS_INCLUDE_PATH=|PYTHONPATH=|OMP_NUM_THREADS=|PYTORCH_CUDA_ALLOC_CONF=)' | sort
    printf 'ARGV:'
    for a in "$PYTHON" -u -m sglang.launch_server "$@"; do
        if [ "$a" = "__REDACTED__" ]; then
            printf ' <REDACTED>'
        else
            printf ' %q' "$a"
        fi
    done
    printf '\n'
}

if [ $# -eq 0 ] || [[ "$1" == -* ]]; then
    exec "$PYTHON" -u -m sglang.launch_server "$@"
fi

MODE="$1"
if [ "$MODE" = "ds41f" ]; then
    shift
    DRY_RUN=0
    EXTRA_ARGS=()
    while [ $# -gt 0 ]; do
        if [ "$1" = "--dry-run-args" ]; then
            DRY_RUN=1
            shift
        else
            EXTRA_ARGS+=("$1")
            shift
        fi
    done

    MODEL_PATH="${XTS_MODEL_PATH:-/home/user/lvllm/models/DeepSeek-V4.1-Flash-1214}"
    PORT="${XTS_PROD_PORT:-8700}"
    HOST="${XTS_PROD_HOST:-0.0.0.0}"
    TP_SIZE="${XTS_TP_SIZE:-2}"
    KEY_FILE="${XTS_API_KEY_FILE:-/home/user/lvllm/gateway/upstream.key}"

    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

    # Native A100 SM80 hybrid runtime configuration (strict 4-bit MXFP4 + Tile-Ring + Phase 1-4)
    export XTS_CPU_EXPERTS="${XTS_CPU_EXPERTS:-1}"
    export XTS_TILE_E="${XTS_TILE_E:-48}"
    export XTS_HOT_EXPERTS_BUDGET_GB="${XTS_HOT_EXPERTS_BUDGET_GB:-auto}"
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

    export XIAOTU_MOE_NO_AUTO_EP="${XIAOTU_MOE_NO_AUTO_EP:-1}"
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
    export SGLANG_OPT_DEEPGEMM_HC_PRENORM="${SGLANG_OPT_DEEPGEMM_HC_PRENORM:-0}"
    export SGLANG_FP8_PAGED_MQA_LOGITS_TORCH="${SGLANG_FP8_PAGED_MQA_LOGITS_TORCH:-1}"
    export SGLANG_DSV41_TORCH_PREFILL_INDEXER="${SGLANG_DSV41_TORCH_PREFILL_INDEXER:-1}"
    export SGLANG_OPT_DSV4_NONPAGED_INDEXER="${SGLANG_OPT_DSV4_NONPAGED_INDEXER:-0}"
    export SGLANG_OPT_USE_TILELANG_MHC_PRE="${SGLANG_OPT_USE_TILELANG_MHC_PRE:-1}"
    export SGLANG_OPT_USE_TILELANG_MHC_POST="${SGLANG_OPT_USE_TILELANG_MHC_POST:-1}"
    export SGLANG_OPT_USE_FLASHINFER_MHC="${SGLANG_OPT_USE_FLASHINFER_MHC:-0}"

    if [ "${XTS_DSPARK:-1}" = "1" ]; then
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

    SERVER_ARGS=(
        --model-path "$MODEL_PATH"
        --served-model-name "${XTS_SERVED_MODEL:-DeepSeek-V4.1-Flash}"
        --host "$HOST"
        --port "$PORT"
        --tp-size "$TP_SIZE"
        --trust-remote-code
        --cuda-graph-backend-prefill disabled
        --enable-decoder-swa-bounded-replay
        --reasoning-parser deepseek-v41
        --tool-call-parser deepseekv41
        --context-length "${XTS_CTX_LEN:-1048576}"
        --max-running-requests "${XTS_MAX_RUNNING_REQS:-16}"
        --swa-prefix-tails "${XTS_SWA_PREFIX_TAILS:-2}"
        --chunked-prefill-size "${XTS_CHUNKED_PREFILL_SIZE:-8192}"
        --disable-custom-all-reduce
        --mem-fraction-static "${XTS_MEM_FRAC:-0.83}"
        --cuda-graph-max-bs-decode "${XTS_CG_MAX_BS:-16}"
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

    if [ "$DRY_RUN" = "1" ]; then
        if ! _has_arg --api-key "${SERVER_ARGS[@]}" && [ -s "$KEY_FILE" ]; then
            SERVER_ARGS+=(--api-key "__REDACTED__")
        fi
        _print_dry_run "ds41f" "${SERVER_ARGS[@]}"
        exit 0
    fi

    if ! _has_arg --api-key "${SERVER_ARGS[@]}" && [ -s "$KEY_FILE" ]; then
        SERVER_ARGS+=(--api-key "$(tr -d '\r\n' < "$KEY_FILE")")
    fi

    exec "$PYTHON" -u -m sglang.launch_server "${SERVER_ARGS[@]}"
fi

if [ "$MODE" = "qwen4" ]; then
    shift
    DRY_RUN=0
    EXTRA_ARGS=()
    while [ $# -gt 0 ]; do
        if [ "$1" = "--dry-run-args" ]; then
            DRY_RUN=1
            shift
        else
            EXTRA_ARGS+=("$1")
            shift
        fi
    done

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
    export OMP_NUM_THREADS="${AUX_OMP_NUM_THREADS:-4}"
    export OPENBLAS_NUM_THREADS=4
    export MKL_NUM_THREADS=4
    export TORCH_NUM_THREADS=4
    export TOKENIZERS_PARALLELISM=false
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

    MODEL_PATH="${XTS_AUX_MODEL_PATH:-/home/user/lvllm/models/Qwen4-35B-A3B-NVFP4}"
    export XTS_AUX_MODEL_PATH="$MODEL_PATH"
    DEFAULT_OUTPUT_EDIT="/home/user/lvllm/models/qwen4_uncensored_edit.safetensors"
    if [ -z "${XTS_QWEN4_OUTPUT_EDIT_PATH+x}" ] && [ -f "$DEFAULT_OUTPUT_EDIT" ]; then
        export XTS_QWEN4_OUTPUT_EDIT_PATH="$DEFAULT_OUTPUT_EDIT"
    fi
    export XTS_QWEN4_OUTPUT_EDIT_SCALE="${XTS_QWEN4_OUTPUT_EDIT_SCALE:-1.0}"
    KEY_FILE="${XTS_API_KEY_FILE:-/home/user/lvllm/gateway/upstream.key}"

    SERVER_ARGS=(
        --model-path "$MODEL_PATH"
        --tokenizer-path "${XTS_AUX_TOKENIZER_PATH:-$MODEL_PATH}"
        --chat-template "${XTS_AUX_CHAT_TEMPLATE:-$MODEL_PATH/tokenizer-compat/chat_template.jinja}"
        --served-model-name "${XTS_AUX_SERVED_MODEL:-Qwen4-35B-A3B}"
        --host "${XTS_AUX_HOST:-127.0.0.1}"
        --port "${XTS_AUX_PORT:-8701}"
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
    )
    if [ "${XTS_AUX_ENABLE_MTP:-1}" = "1" ]; then
        SERVER_ARGS+=(
            --speculative-algorithm NEXTN
            --speculative-num-steps "${XTS_AUX_SPEC_STEPS:-3}"
            --speculative-eagle-topk 1
            --speculative-num-draft-tokens "${XTS_AUX_SPEC_DRAFT_TOKENS:-4}"
        )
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
    if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
        SERVER_ARGS+=("${EXTRA_ARGS[@]}")
    fi

    if [ "$DRY_RUN" = "1" ]; then
        if ! _has_arg --api-key "${SERVER_ARGS[@]}" && [ -s "$KEY_FILE" ]; then
            SERVER_ARGS+=(--api-key "__REDACTED__")
        fi
        _print_dry_run "qwen4" "${SERVER_ARGS[@]}"
        exit 0
    fi

    if ! _has_arg --api-key "${SERVER_ARGS[@]}" && [ -s "$KEY_FILE" ]; then
        SERVER_ARGS+=(--api-key "$(tr -d '\r\n' < "$KEY_FILE")")
    fi

    exec "$PYTHON" -u -m sglang.launch_server "${SERVER_ARGS[@]}"
fi

exec "$@"
