#!/usr/bin/env bash
set -euo pipefail

# Whole-layer-resident GPU/CPU hybrid launcher for nvidia/Qwen3.8-Flash-Next-NVFP4.
# Enforces 4x256K (1,048,576 tokens) KV Cache capacity and zero hot-expert pool.

WORKSPACE="${WORKSPACE:-/content/work}"
MODEL_DIR="${MODEL_DIR:-${WORKSPACE}/models/Qwen3.8-Flash-Next-NVFP4}"
SGLANG_DIR="${SGLANG_DIR:-${WORKSPACE}/sglang}"
XLLM_DIR="${XLLM_DIR:-${WORKSPACE}/Xiaotu-LLM}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

PORT="${PORT:-30000}"
HOST="${HOST:-0.0.0.0}"
LOG_FILE="${LOG_FILE:-${WORKSPACE}/sglang_qwen38_hybrid.log}"

# Whole-layer residency & 4x256K KV defaults
export XTS_CPU_EXPERTS="${XTS_CPU_EXPERTS:-1}"
export XTS_KV_MODE="${XTS_KV_MODE:-bf16}"                  # bf16 | fp8_e4m3
export XTS_ENABLE_MTP="${XTS_ENABLE_MTP:-0}"                # 0 | 1
export XTS_GPU_RESIDENT_LAYERS="${XTS_GPU_RESIDENT_LAYERS:-auto}"
export XTS_GPU_PREFILL_MIN_TOKENS="${XTS_GPU_PREFILL_MIN_TOKENS:-64}"
export XTS_NVFP4_PREFILL_MODE="${XTS_NVFP4_PREFILL_MODE:-auto}"  # auto | gpu_ring | cpu
export XTS_TILE_E="${XTS_TILE_E:-64}"
export XTS_MAX_DECODE_TOKENS="${XTS_MAX_DECODE_TOKENS:-512}"
export XIAOTU_MOE_NO_AUTO_EP=1
export XIAOTU_MOE_ASYNC_NOCAPTURE=1
export SGLANG_SM12X_W4A4_PREFILL_MIN_TOKENS="${SGLANG_SM12X_W4A4_PREFILL_MIN_TOKENS:-64}"
export SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB="${SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB:-8}"

PLE_BACKEND="${XTS_PLE_BACKEND:-pinned}"                    # pinned | safetensors | file
CONTEXT_LEN="${CONTEXT_LEN:-262144}"
MAX_REQS="${MAX_REQS:-4}"
MAX_KV_TOKENS="${MAX_KV_TOKENS:-1048576}"                   # 4 * 262144
MAMBA_CACHE_SIZE="${MAMBA_CACHE_SIZE:-16}"
MEM_FRACTION="${MEM_FRACTION:-0.90}"
DISABLE_RADIX="${DISABLE_RADIX:-0}"
BACKGROUND="${BACKGROUND:-0}"

export PYTHONPATH="${XLLM_DIR}:${SGLANG_DIR}/python:${PYTHONPATH:-}"

# Auto-detect GPU SM to select optimal NVFP4 runner backend for GPU-resident layers
GPU_SM="$("${PYTHON_BIN}" -c "import torch; c=torch.cuda.get_device_capability(0); print(f'{c[0]}{c[1]}')" 2>/dev/null || echo "120")"
if [[ -n "${MOE_BACKEND:-}" ]]; then
  RESOLVED_MOE_BACKEND="${MOE_BACKEND}"
elif [[ "${GPU_SM}" -ge 120 ]]; then
  RESOLVED_MOE_BACKEND="sm12x_nvfp4_bf16"
else
  RESOLVED_MOE_BACKEND="marlin"
fi

if [[ "${XTS_KV_MODE}" == "fp8" || "${XTS_KV_MODE}" == "fp8_e4m3" ]]; then
  KV_DTYPE_ARG="fp8_e4m3"
  export XTS_KV_MODE="fp8_e4m3"
else
  KV_DTYPE_ARG="auto"
  export XTS_KV_MODE="bf16"
fi

# Print budget check before booting
"${PYTHON_BIN}" -c "
import sys
sys.path.insert(0, '${SCRIPT_DIR}')
from cuda_hybrid_nvfp4_moe import plan_vram_budget, parse_resident_layers
import torch
vram = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 95.5
plan = plan_vram_budget(vram_gib=vram, kv_mode='${XTS_KV_MODE}', kv_tokens=${MAX_KV_TOKENS}, enable_mtp=(${XTS_ENABLE_MTP}!=0), tile_experts=${XTS_TILE_E}, cpu_prefill_ring=('${XTS_NVFP4_PREFILL_MODE}'!='cpu'))
res = parse_resident_layers('${XTS_GPU_RESIDENT_LAYERS}', default_auto_count=plan['recommended_resident_layers'])
print('[xts-plan]', plan)
print(f'[xts-plan] GPU resident layers ({len(res)}/48): {sorted(res)}')
assert plan['fits_kv_target'], f'VRAM {vram:.1f} GiB cannot hold 4x256K KV cache!'
"

EXTRA_ARGS=(
  --model-path "${MODEL_DIR}"
  --served-model-name "Qwen3.8-Flash-Next-NVFP4"
  --host "${HOST}"
  --port "${PORT}"
  --tp 1
  --trust-remote-code
  --moe-runner-backend "${RESOLVED_MOE_BACKEND}"
  --kv-cache-dtype "${KV_DTYPE_ARG}"
  --context-length "${CONTEXT_LEN}"
  --max-running-requests "${MAX_REQS}"
  --max-total-tokens "${MAX_KV_TOKENS}"
  --max-mamba-cache-size "${MAMBA_CACHE_SIZE}"
  --mem-fraction-static "${MEM_FRACTION}"
  --mamba-ssm-dtype bfloat16
  --linear-attn-decode-backend flashinfer
  --ple-offload-embedding
  --ple-offload-backend "${PLE_BACKEND}"
  --mm-attention-backend sdpa
  --reasoning-parser qwen3
  --tool-call-parser qwen3_coder
)

if [[ "${PLE_BACKEND}" == "file" ]]; then
  PLE_DIR="${PLE_DIR:-${WORKSPACE}/ple_cache}"
  mkdir -p "${PLE_DIR}"
  EXTRA_ARGS+=(--ple-offload-dir "${PLE_DIR}")
fi

if [[ "${DISABLE_RADIX}" == "1" ]]; then
  EXTRA_ARGS+=(--disable-radix-cache)
fi

if [[ "${XTS_ENABLE_MTP}" == "1" ]]; then
  EXTRA_ARGS+=(
    --speculative-algorithm NEXTN
    --speculative-num-steps 3
    --speculative-eagle-topk 1
    --speculative-num-draft-tokens 4
  )
fi

echo "Launching sglang.launch_server on ${HOST}:${PORT} (MOE=${RESOLVED_MOE_BACKEND}, KV=${KV_DTYPE_ARG}, RESIDENT=${XTS_GPU_RESIDENT_LAYERS}, PLE=${PLE_BACKEND}, MTP=${XTS_ENABLE_MTP})"
echo "Log file: ${LOG_FILE}"

if [[ "${BACKGROUND}" == "1" ]]; then
  nohup "${PYTHON_BIN}" -m sglang.launch_server "${EXTRA_ARGS[@]}" >"${LOG_FILE}" 2>&1 &
  echo $! > "${WORKSPACE}/sglang.pid"
  echo "Started in background PID=$(cat "${WORKSPACE}/sglang.pid")"
else
  exec "${PYTHON_BIN}" -m sglang.launch_server "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"
fi
