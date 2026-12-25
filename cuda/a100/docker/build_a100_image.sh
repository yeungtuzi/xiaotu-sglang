#!/usr/bin/env bash
# Build xiaotu/sglang-a100:cuda-cu130-20261223 on the A100 host from local xiaotu-sglang HEAD
# + existing read-only host CUDA 13.0, conda env, SGLang 98fce73d, xiaotu_moe_zen4, and
# hash-matched prebuilt SM80 .so extensions. Never touches live :8700/:8701 or GPU VRAM.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SSH_CFG="${A100_SSH_CFG:-/root/lvllm/tmp/sshcfg}"
SSH_HOST="${A100_SSH_HOST:-gpu}"
TAG="${IMAGE_TAG:-xiaotu/sglang-a100:cuda-cu130-20261225-tiered}"
LATEST_TAG="${IMAGE_LATEST_TAG:-xiaotu/sglang-a100:cuda-latest}"
TAG_LATEST="${TAG_LATEST:-1}"
STAGE="/home/user/lvllm/tmp/xts_a100_docker_build"

MXFP4_HASH="$(sha256sum "${REPO_ROOT}/cuda/a100/sm80_mxfp4_bf16.cu" | cut -c1-12)"
QWEN4_HASH="$(sha256sum "${REPO_ROOT}/cuda/a100/sm80_qwen4_kernels.cu" | cut -c1-12)"
TIERED_KV_HASH="$(sha256sum "${REPO_ROOT}/cuda/a100/sm80_tiered_kv_kernels.cu" | cut -c1-12)"
CPU_GATHER_HASH="$(sha256sum "${REPO_ROOT}/cuda/a100/cpu_tiered_kv_gather.cpp" | cut -c1-12)"
echo "[build_a100_image] tag=${TAG} tag_latest=${TAG_LATEST} mxfp4=${MXFP4_HASH} qwen4=${QWEN4_HASH} tiered=${TIERED_KV_HASH} cpu_gather=${CPU_GATHER_HASH}"

ssh -F "$SSH_CFG" "$SSH_HOST" "ulimit -c 0; rm -rf '$STAGE' && mkdir -p '$STAGE/_upload'"
tar -C "$REPO_ROOT" -cf - \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='cuda/a100/docker' \
  cuda/a100 \
  common/patches \
  musa/src/python/sglang/srt/entrypoints/openai/encoding_dsv41.py \
  | ssh -F "$SSH_CFG" "$SSH_HOST" "ulimit -c 0; tar -C '$STAGE/_upload' -xf -"
tar -C "$SCRIPT_DIR" -cf - Dockerfile entrypoint.sh verify_ds41f_cpu_only.py \
  | ssh -F "$SSH_CFG" "$SSH_HOST" "ulimit -c 0; tar -C '$STAGE' -xf -"

ssh -F "$SSH_CFG" "$SSH_HOST" bash -s -- "$STAGE" "$MXFP4_HASH" "$QWEN4_HASH" "$TIERED_KV_HASH" "$CPU_GATHER_HASH" "$TAG" "$LATEST_TAG" "$TAG_LATEST" <<'EOF'
set -euo pipefail
ulimit -c 0
export CUDA_VISIBLE_DEVICES=""
STAGE="$1"
MXFP4_HASH="$2"
QWEN4_HASH="$3"
TIERED_KV_HASH="$4"
CPU_GATHER_HASH="$5"
TAG="$6"
LATEST_TAG="$7"
TAG_LATEST="$8"
HOST_BASE=/home/user/lvllm/xiaotu-sglang
HOST_CONDA=/home/user/anaconda3/envs/xiaotu-sglang
HOST_CUDA13=/home/user/lvllm/tmp/cuda13

XTS="$STAGE/xiaotu-sglang"
mkdir -p "$XTS/a100" "$XTS/tools" "$XTS/src/python/sglang/srt/entrypoints/openai" \
         "$XTS/sglang" "$XTS/cuda_home" "$XTS/sm80_mxfp4_ext" "$XTS/sm80_qwen4_ext" "$XTS/sm80_tiered_kv_ext"

# 1) Populate dual-layout SSOT (a100/, tools/, src/python/...) and clean SGLang 98fce73d
cp -a "$STAGE/_upload/cuda/a100/." "$XTS/a100/"
cp -a "$STAGE/_upload/common/patches/." "$XTS/tools/"
cp -f "$STAGE/_upload/musa/src/python/sglang/srt/entrypoints/openai/encoding_dsv41.py" \
      "$XTS/src/python/sglang/srt/entrypoints/openai/encoding_dsv41.py"

git -C "$HOST_BASE/sglang" archive 98fce73d | tar -x -C "$XTS/sglang"
SGL="$XTS/sglang/python/sglang"
cp -f "$XTS/a100/cuda_hybrid_moe.py" "$SGL/srt/layers/moe/cuda_hybrid_moe.py"
cp -f "$XTS/a100/dspark_adaptive.py" "$SGL/srt/speculative/dspark_components/dspark_adaptive.py"
cp -f "$XTS/a100/dspark_draft_lmhead.py" "$SGL/srt/speculative/dspark_components/dspark_draft_lmhead.py"
cp -f "$XTS/a100/dspark_recall.py" "$SGL/srt/speculative/dspark_components/dspark_recall.py"
cp -f "$XTS/a100/dspark_superblock.py" "$SGL/srt/speculative/dspark_components/dspark_superblock.py"
cp -f "$XTS/a100/sm80_mxfp4_bf16.cu" "$SGL/srt/layers/moe/sm80_mxfp4_bf16.cu"
cp -f "$XTS/a100/sm80_mxfp4_ops.py" "$SGL/srt/layers/moe/sm80_mxfp4_ops.py"
cp -f "$XTS/a100/sm80_qwen4_kernels.cu" "$SGL/srt/layers/sm80_qwen4_kernels.cu"
cp -f "$XTS/a100/sm80_qwen4_opt.py" "$SGL/srt/layers/sm80_qwen4_opt.py"
cp -f "$XTS/a100/sm80_sparse_mla.py" "$SGL/kernels/ops/attention/sm80_sparse_mla.py"
cp -f "$XTS/a100/tiered_sparse_kv.py" "$SGL/kernels/ops/attention/tiered_sparse_kv.py"
cp -f "$XTS/a100/sm80_tiered_kv_kernels.cu" "$SGL/kernels/ops/attention/sm80_tiered_kv_kernels.cu"
cp -f "$XTS/a100/cpu_tiered_kv_gather.cpp" "$SGL/kernels/ops/attention/cpu_tiered_kv_gather.cpp"
cp -f "$XTS/src/python/sglang/srt/entrypoints/openai/encoding_dsv41.py" \
      "$SGL/srt/entrypoints/openai/encoding_dsv41.py"

"$HOST_CONDA/bin/python" "$XTS/a100/patch_sglang_a100.py" --sglang-root "$SGL"
"$HOST_CONDA/bin/python" "$XTS/a100/patch_sglang_a100.py" --sglang-root "$SGL" --check
find "$XTS" -name '*.bak_a100' -delete

# 2) cuda_home symlinks, GCC 16 xiaotu_moe_zen4, and exact hash-matched SM80 .so
ln -s /home/user/lvllm/tmp/cuda13/bin "$XTS/cuda_home/bin"
ln -s /home/user/lvllm/tmp/cuda13/targets/x86_64-linux/include "$XTS/cuda_home/include"
ln -s /home/user/lvllm/tmp/cuda13/lib "$XTS/cuda_home/lib"
ln -s /home/user/lvllm/tmp/cuda13/lib "$XTS/cuda_home/lib64"
ln -s /home/user/lvllm/tmp/cuda13/nvvm "$XTS/cuda_home/nvvm"

nice -n 10 ionice -c 3 cp -a "$HOST_BASE/xiaotu_moe_zen4" "$XTS/xiaotu_moe_zen4"
cp -a "$HOST_BASE/sm80_mxfp4_ext/sm80_mxfp4_bf16_${MXFP4_HASH}."*.so "$XTS/sm80_mxfp4_ext/"

# Copy hash-matched SM80 Qwen4 / TieredKV / CPU-gather .so if prebuilt on host; else compile offline into $XTS
if compgen -G "$HOST_BASE/sm80_qwen4_ext/sm80_qwen4_kernels_${QWEN4_HASH}."*.so >/dev/null; then
  cp -a "$HOST_BASE/sm80_qwen4_ext/sm80_qwen4_kernels_${QWEN4_HASH}."*.so "$XTS/sm80_qwen4_ext/"
elif compgen -G "/home/user/lvllm/tmp/xts_tiered_kv_test/ext_qwen4/sm80_qwen4_kernels_${QWEN4_HASH}."*.so >/dev/null; then
  cp -a "/home/user/lvllm/tmp/xts_tiered_kv_test/ext_qwen4/sm80_qwen4_kernels_${QWEN4_HASH}."*.so "$XTS/sm80_qwen4_ext/"
else
  PYTHONPATH="$XTS/sglang/python" \
  CUDA_HOME="$HOST_BASE/cuda_home" PATH="$HOST_BASE/cuda_home/bin:$PATH" \
  XTS_SM80_QWEN4_BUILD_DIR="$XTS/sm80_qwen4_ext" \
  nice -n 10 "$HOST_CONDA/bin/python" -c "import sys; sys.path.insert(0, '$XTS/a100'); import sm80_qwen4_opt as q; print(q.load_sm80_qwen4_ext().__file__)"
fi

if compgen -G "$HOST_BASE/sm80_tiered_kv_ext/sm80_tiered_kv_kernels_${TIERED_KV_HASH}."*.so >/dev/null; then
  cp -a "$HOST_BASE/sm80_tiered_kv_ext/sm80_tiered_kv_kernels_${TIERED_KV_HASH}."*.so "$XTS/sm80_tiered_kv_ext/"
elif compgen -G "/home/user/lvllm/tmp/xts_tiered_kv_test/ext_tiered/sm80_tiered_kv_kernels_${TIERED_KV_HASH}."*.so >/dev/null; then
  cp -a "/home/user/lvllm/tmp/xts_tiered_kv_test/ext_tiered/sm80_tiered_kv_kernels_${TIERED_KV_HASH}."*.so "$XTS/sm80_tiered_kv_ext/"
else
  PYTHONPATH="$XTS/sglang/python" \
  CUDA_HOME="$HOST_BASE/cuda_home" PATH="$HOST_BASE/cuda_home/bin:$PATH" \
  XTS_SM80_TIERED_KV_BUILD_DIR="$XTS/sm80_tiered_kv_ext" \
  nice -n 10 "$HOST_CONDA/bin/python" -c "import sys; sys.path.insert(0, '$XTS/a100'); import tiered_sparse_kv as t; print(t.load_sm80_tiered_kv_ext(required=True).__file__)"
fi

if compgen -G "$HOST_BASE/sm80_tiered_kv_ext/cpu_tiered_kv_gather_${CPU_GATHER_HASH}."*.so >/dev/null; then
  cp -a "$HOST_BASE/sm80_tiered_kv_ext/cpu_tiered_kv_gather_${CPU_GATHER_HASH}."*.so "$XTS/sm80_tiered_kv_ext/"
elif compgen -G "/home/user/lvllm/tmp/xts_tiered_kv_test/ext_tiered/cpu_tiered_kv_gather_${CPU_GATHER_HASH}."*.so >/dev/null; then
  cp -a "/home/user/lvllm/tmp/xts_tiered_kv_test/ext_tiered/cpu_tiered_kv_gather_${CPU_GATHER_HASH}."*.so "$XTS/sm80_tiered_kv_ext/"
else
  PYTHONPATH="$XTS/sglang/python" \
  CUDA_HOME="$HOST_BASE/cuda_home" PATH="$HOST_BASE/cuda_home/bin:$PATH" \
  XTS_SM80_TIERED_KV_BUILD_DIR="$XTS/sm80_tiered_kv_ext" \
  nice -n 10 "$HOST_CONDA/bin/python" -c "import sys; sys.path.insert(0, '$XTS/a100'); import tiered_sparse_kv as t; print(t.load_cpu_tiered_kv_ext(required=True).__file__)"
fi
# Clean build lock files so image stays tidy
rm -f "$XTS/sm80_qwen4_ext/".build_*.lock "$XTS/sm80_tiered_kv_ext/".build_*.lock

# 3) Stage cuda13 + conda_env (read-only from host; drop stale host editable .pth/.py & __pycache__)
rm -rf "$STAGE/_upload"
echo "[stage] copying cuda13 + conda_env (detached-friendly)..."
nohup bash -c "
set -euo pipefail
ulimit -c 0
nice -n 10 ionice -c 3 cp -a '$HOST_CUDA13' '$STAGE/cuda13'
nice -n 10 ionice -c 3 cp -a '$HOST_CONDA' '$STAGE/conda_env'
rm -f '$STAGE/conda_env/lib/python3.12/site-packages/__editable__.vllm-'*.pth \
      '$STAGE/conda_env/lib/python3.12/site-packages/__editable__.vllm_xiaotu_moe'* \
      '$STAGE/conda_env/lib/python3.12/site-packages/__editable__.vllm_xtu_moe'* \
      '$STAGE/conda_env/lib/python3.12/site-packages/__editable___vllm_'*.py
find '$STAGE/conda_env' '$STAGE/xiaotu-sglang' -type d -name __pycache__ -prune -exec rm -rf {} +
if [ '$TAG_LATEST' = '1' ]; then
  sudo -n docker build -t '$TAG' -t '$LATEST_TAG' '$STAGE'
else
  sudo -n docker build -t '$TAG' '$STAGE'
fi
echo BUILD_EXIT=0
" >"$STAGE/build.log" 2>&1 </dev/null &
echo "BUILD_PID=$!"
EOF
