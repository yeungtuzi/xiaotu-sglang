#!/usr/bin/env bash
set -euo pipefail

# Jetson AGX Thor (sm_110, 122 GiB unified memory) feat/sm110 production launch:
# - PLE/Engram offloaded to checkpoint safetensors mmap with 2 GiB LRU RSS budget
# - KV cache capped at 2 x 256K (524,288 tokens), mem-fraction-static=0.42
# - Max concurrency capped at 2 (overflow requests queue), Mamba slots = 16
# - MTP (NEXTN) speculative decoding (3 steps, topk=1, 4 draft tokens)
# - Multimodal Vision (SDPA) + Thinking/Reasoning + Qwen3Coder tool parsing
# - SM110 bandwidth & GDN optimizations:
#   * SGLANG_SM110_FP8_DENSE=1: rowwise FP8 W8A8 for GDN/QSA projections (1.55-1.84x)
#   * --lm-head-dtype fp8_e4m3: target lm_head rowwise FP8 (2.04x)
#   * --enable-nvfp4-draft-lm-head: draft-only Marlin NVFP4 lm_head (3.36x)
#   * --enable-fp8-shared-expert (+mtp) & --enable-fp8-hc-mix (MXFP8 HC)
#   * --mamba-ssm-dtype bfloat16 --linear-attn-decode-backend flashinfer

CONTAINER_NAME="${CONTAINER_NAME:-xiaotu-sglang-qwen4}"
IMAGE="${IMAGE:-xiaotu-sglang-thor:sm110}"
MODEL_DIR="${MODEL_DIR:-/home/liuzhanyuan/models/Qwen4-35B-A3B-NVFP4}"
CODE_DIR="${CODE_DIR:-/home/liuzhanyuan/xiaotu-sglang/python}"
CACHE_DIR="${CACHE_DIR:-/home/liuzhanyuan/.cache/sglang-thor}"
PORT="${PORT:-8700}"
ENABLE_SM110_OPT="${ENABLE_SM110_OPT:-1}"
SM110_FP8_DENSE="${SGLANG_SM110_FP8_DENSE:-1}"

mkdir -p "${CACHE_DIR}"
docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

EXTRA_ARGS=()
EXTRA_ENV=()
EXTRA_MOUNTS=()

if [[ "${XTS_SLEEP_ON_IDLE:-1}" == "0" ]]; then
  EXTRA_ARGS+=(--no-sleep-on-idle)
else
  EXTRA_ARGS+=(--sleep-on-idle)
fi

DEFAULT_OUTPUT_EDIT="${MODEL_DIR%/*}/qwen4_uncensored_edit.safetensors"
if [[ -z "${XTS_QWEN4_OUTPUT_EDIT_PATH+x}" && -f "${DEFAULT_OUTPUT_EDIT}" ]]; then
  OUTPUT_EDIT_HOST="${DEFAULT_OUTPUT_EDIT}"
else
  OUTPUT_EDIT_HOST="${XTS_QWEN4_OUTPUT_EDIT_PATH:-}"
fi
OUTPUT_EDIT_SCALE="${XTS_QWEN4_OUTPUT_EDIT_SCALE:-1.0}"
if [[ -n "${OUTPUT_EDIT_HOST}" && "${OUTPUT_EDIT_SCALE}" != "0" && "${OUTPUT_EDIT_SCALE}" != "0.0" ]]; then
  if [[ ! -f "${OUTPUT_EDIT_HOST}" ]]; then
    echo "ERROR: XTS_QWEN4_OUTPUT_EDIT_PATH not found: ${OUTPUT_EDIT_HOST}" >&2
    exit 2
  fi
  EXTRA_MOUNTS+=(-v "${OUTPUT_EDIT_HOST}:/models/qwen4_output_edit.safetensors:ro")
  EXTRA_ENV+=(
    -e "XTS_QWEN4_OUTPUT_EDIT_PATH=/models/qwen4_output_edit.safetensors"
    -e "XTS_QWEN4_OUTPUT_EDIT_SCALE=${OUTPUT_EDIT_SCALE}"
  )
fi

if [[ "${ENABLE_SM110_OPT}" == "1" ]]; then
  EXTRA_ENV+=(
    -e "SGLANG_SM110_FP8_DENSE=${SM110_FP8_DENSE}"
  )
  EXTRA_ARGS+=(
    --lm-head-dtype fp8_e4m3
    --enable-nvfp4-draft-lm-head
    --enable-fp8-shared-expert
    --enable-fp8-shared-expert-mtp
    --enable-fp8-hc-mix
    --mamba-ssm-dtype bfloat16
    --linear-attn-decode-backend flashinfer
  )
fi

exec docker run -d --name "${CONTAINER_NAME}" \
  --restart unless-stopped \
  --gpus all --ipc=host --network=host \
  -e SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 \
  -e SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB=2 \
  "${EXTRA_ENV[@]}" \
  "${EXTRA_MOUNTS[@]}" \
  -v "${MODEL_DIR}:/models/Qwen4-35B-A3B-NVFP4:ro" \
  -v "${CODE_DIR}:/workspace/sglang/python:ro" \
  -v "${CACHE_DIR}:/root/.cache" \
  --entrypoint python3 "${IMAGE}" \
  -m sglang.launch_server \
    --model-path /models/Qwen4-35B-A3B-NVFP4 \
    --served-model-name Qwen4-35B-A3B-NVFP4 \
    --host 0.0.0.0 --port "${PORT}" \
    --tp 1 --trust-remote-code \
    --chat-template "${CHAT_TEMPLATE:-/models/Qwen4-35B-A3B-NVFP4/tokenizer-compat/chat_template.jinja}" \
    --mm-attention-backend "${MM_ATTN_BACKEND:-sdpa}" \
    --reasoning-parser "${REASONING_PARSER:-qwen3}" \
    --tool-call-parser "${TOOL_CALL_PARSER:-qwen3_coder}" \
    --enable-cache-report \
    --moe-runner-backend flashinfer_cutlass \
    --mem-fraction-static 0.42 \
    --context-length 524288 \
    --max-total-tokens 524288 \
    --max-mamba-cache-size 16 \
    --max-running-requests 2 \
    --ple-offload-embedding --ple-offload-backend safetensors \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    "${EXTRA_ARGS[@]}"
