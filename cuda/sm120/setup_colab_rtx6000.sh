#!/usr/bin/env bash
set -euo pipefail

# Turnkey installer for Colab RTX PRO 6000 (SM120) / cloud CUDA hosts:
#   1. Checks disk space & GPU capability
#   2. Clones lovedheart/sglang (qsa-on-main), yeungtuzi/xiaotu-sglang, yeungtuzi/Xiaotu-LLM
#   3. Applies SM120 NVFP4 whole-layer hybrid SGLang patch + installs cuda_hybrid_nvfp4_moe.py
#   4. Patches Xiaotu-LLM/xiaotu_moe with NVFP4 groupK=16 fast path & builds ONLY host's optimal ISA
#      (caches compiled .so in DRIVE_CACHE_DIR if provided to save Colab compute units!)
#   5. Runs offline sanity check + downloads nvidia/Qwen3.8-Flash-Next-NVFP4 via hf_transfer

WORKSPACE="${WORKSPACE:-/content/work}"
MODEL_ID="${MODEL_ID:-nvidia/Qwen3.8-Flash-Next-NVFP4}"
MODEL_DIR="${MODEL_DIR:-${WORKSPACE}/models/Qwen3.8-Flash-Next-NVFP4}"
DRIVE_CACHE_DIR="${DRIVE_CACHE_DIR:-/content/drive/MyDrive/xiaotu_sglang_cache}"
SGLANG_REPO="${SGLANG_REPO:-https://github.com/lovedheart/sglang.git}"
SGLANG_BRANCH="${SGLANG_BRANCH:-qsa-on-main}"
XIAOTU_SGLANG_REPO="${XIAOTU_SGLANG_REPO:-https://github.com/yeungtuzi/xiaotu-sglang.git}"
XIAOTU_LLM_REPO="${XIAOTU_LLM_REPO:-https://github.com/yeungtuzi/Xiaotu-LLM.git}"
SKIP_MODEL_DOWNLOAD="${SKIP_MODEL_DOWNLOAD:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_XTS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${WORKSPACE}" "${MODEL_DIR}"

echo "=== [1/6] Checking GPU & Disk ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader || true
FREE_GIB=$("${PYTHON_BIN}" -c "import shutil; print(int(shutil.disk_usage('${WORKSPACE}').free / (1024**3)))")
echo "Workspace ${WORKSPACE} free disk: ${FREE_GIB} GiB"
if [[ "${SKIP_MODEL_DOWNLOAD}" != "1" && "${FREE_GIB}" -lt 140 ]]; then
  echo "ERROR: Free disk ${FREE_GIB} GiB < 140 GiB needed for ${MODEL_ID} (123.5 GiB) + repos." >&2
  echo "Tip: Set MODEL_DIR to a larger disk or run SKIP_MODEL_DOWNLOAD=1 to build first." >&2
  exit 1
fi

echo "=== [2/6] Installing light Python build/download deps ==="
"${PYTHON_BIN}" -m pip install -q -U pip pybind11 ninja packaging huggingface_hub hf_transfer

SGLANG_DIR="${WORKSPACE}/sglang"
XTS_DIR="${WORKSPACE}/xiaotu-sglang"
XLLM_DIR="${WORKSPACE}/Xiaotu-LLM"

echo "=== [3/6] Syncing repositories ==="
if [[ ! -d "${SGLANG_DIR}/.git" ]]; then
  git clone --depth 1 --branch "${SGLANG_BRANCH}" "${SGLANG_REPO}" "${SGLANG_DIR}"
fi
if [[ -f "${LOCAL_XTS_ROOT}/cuda/sm120/patch_sglang_sm120_hybrid.py" ]]; then
  XTS_DIR="${LOCAL_XTS_ROOT}"
  echo "Using local xiaotu-sglang at ${XTS_DIR}"
elif [[ ! -d "${XTS_DIR}/.git" ]]; then
  git clone --depth 1 "${XIAOTU_SGLANG_REPO}" "${XTS_DIR}"
fi
if [[ ! -d "${XLLM_DIR}/.git" ]]; then
  git clone --depth 1 "${XIAOTU_LLM_REPO}" "${XLLM_DIR}"
fi

echo "=== [4/6] Installing SGLang runtime deps & applying SM120 NVFP4 hybrid patch ==="
if [[ -d "${SGLANG_DIR}/python" ]]; then
  # Install sglang python deps without overwriting Colab's working torch/cuda if already present
  "${PYTHON_BIN}" -c "import sglang" 2>/dev/null || "${PYTHON_BIN}" -m pip install -q --no-build-isolation -e "${SGLANG_DIR}/python"
fi
"${PYTHON_BIN}" "${XTS_DIR}/cuda/sm120/patch_sglang_sm120_hybrid.py" \
  --sglang-root "${SGLANG_DIR}/python/sglang" --apply
"${PYTHON_BIN}" "${XTS_DIR}/cuda/sm120/patch_sglang_sm120_hybrid.py" \
  --sglang-root "${SGLANG_DIR}/python/sglang" --check

echo "=== [5/6] Patching & building xiaotu_moe (with NVFP4 gk=16 fast path) ==="
"${PYTHON_BIN}" "${XTS_DIR}/cuda/sm120/patch_xiaotu_moe_nvfp4_gk16.py" \
  --xiaotu-moe-root "${XLLM_DIR}/xiaotu_moe/csrc" --apply
"${PYTHON_BIN}" "${XTS_DIR}/cuda/sm120/patch_xiaotu_moe_nvfp4_gk16.py" \
  --xiaotu-moe-root "${XLLM_DIR}/xiaotu_moe/csrc" --check

ISA_VARIANT="$("${PYTHON_BIN}" -c "
import pathlib
txt = pathlib.Path('/proc/cpuinfo').read_text()
flags = set()
for line in txt.splitlines():
    if line.startswith('flags'):
        flags = set(line.split(':', 1)[1].split()); break
if 'avx512f' in flags and ('avx512_bf16' in flags or 'avx512bf16' in flags) and ('avx512_vbmi' in flags or 'avx512vbmi' in flags):
    print('avx512_bf16_vbmi')
elif 'avx512f' in flags and ('avx512_vnni' in flags or 'avx512vnni' in flags):
    print('avx512_vnni')
elif 'avx512f' in flags:
    print('avx512_base')
elif 'avx2' in flags:
    print('avx2')
else:
    print('scalar')
")"
echo "Detected host CPU ISA variant: ${ISA_VARIANT}"

PYBIND_INC="$("${PYTHON_BIN}" -c "import pybind11; print(pybind11.get_include())")"
CACHE_SO_DIR="${DRIVE_CACHE_DIR}/xiaotu_moe_${ISA_VARIANT}_gk16"
if [[ -d "${CACHE_SO_DIR}" ]] && ls "${CACHE_SO_DIR}"/*.so >/dev/null 2>&1; then
  echo "Restoring cached xiaotu_moe .so from ${CACHE_SO_DIR}"
  cp -v "${CACHE_SO_DIR}"/*.so "${XLLM_DIR}/xiaotu_moe/"
else
  (
    cd "${XLLM_DIR}"
    ONLY="${ISA_VARIANT}" \
      PYTHON="${PYTHON_BIN}" \
      PYBIND11_INC="${PYBIND_INC}" \
      bash scripts/build_engine_variants.sh
  )
  if [[ -d "$(dirname "${DRIVE_CACHE_DIR}")" ]]; then
    mkdir -p "${CACHE_SO_DIR}"
    cp -v "${XLLM_DIR}/xiaotu_moe/"*.so "${CACHE_SO_DIR}/" || true
  fi
fi

PYTHONPATH="${XLLM_DIR}:${SGLANG_DIR}/python:${PYTHONPATH:-}" \
  "${PYTHON_BIN}" -c "import xiaotu_moe, sglang.srt.layers.moe.cuda_hybrid_nvfp4_moe as h; print('xiaotu_moe:', xiaotu_moe.__variant__, hasattr(xiaotu_moe, 'MOE_NVFP4'), 'hybrid:', h.__file__)"

echo "=== [6/6] Downloading ${MODEL_ID} ==="
if [[ "${SKIP_MODEL_DOWNLOAD}" == "1" ]]; then
  echo "SKIP_MODEL_DOWNLOAD=1 set; skipping HuggingFace download."
else
  HF_HUB_ENABLE_HF_TRANSFER=1 "${PYTHON_BIN}" -c "
from huggingface_hub import snapshot_download
snapshot_download('${MODEL_ID}', local_dir='${MODEL_DIR}', resume_download=True)
print('Model download complete:', '${MODEL_DIR}')
"
fi

echo "Setup finished cleanly!"
