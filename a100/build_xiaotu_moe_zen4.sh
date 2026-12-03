#!/usr/bin/env bash
# Build an isolated Zen4-tuned (-march=znver4 -mtune=znver4) GCC 16.2.0 copy of
# xiaotu_moe (with SM80 moe4_smallm kernels) into ~/lvllm/xiaotu-sglang/xiaotu_moe_zen4/.
# Leaves ~/lvllm/vllm-xiaotu-moe untouched for clean rollback.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_PKG="${SRC_PKG:-/home/user/lvllm/vllm-xiaotu-moe/xiaotu_moe}"
WORK_SRC="${WORK_SRC:-/home/user/lvllm/xiaotu-sglang/xiaotu_moe_zen4_src}"
OUT_PKG="${OUT_PKG:-/home/user/lvllm/xiaotu-sglang/xiaotu_moe_zen4/xiaotu_moe}"
PYTHON="${PYTHON:-/home/user/anaconda3/envs/xiaotu-sglang/bin/python}"
CXX_BIN="${CXX_BIN:-/home/user/gcc16/bin/g++-sysroot}"
CUDA_ROOT="${CUDA_ROOT:-/home/user/lvllm/xiaotu-sglang/cuda_home}"
NVCC_BIN="${NVCC_BIN:-$CUDA_ROOT/bin/nvcc}"
NVCC_HOST_CXX="${NVCC_HOST_CXX:-/usr/bin/g++-11}"
ONLY="${ONLY:-avx512_bf16_vbmi avx512_bf16_vbmi_base avx512_bf16_vbmi_pf16 avx512_bf16_vbmi_mr4nr4}"

if [[ ! -d "$SRC_PKG/csrc" ]]; then
  echo "!! Missing source pkg: $SRC_PKG/csrc" >&2
  exit 2
fi
if [[ ! -x "$CXX_BIN" ]]; then
  echo "!! Missing GCC 16 C++ compiler: $CXX_BIN" >&2
  exit 2
fi
if [[ ! -x "$NVCC_BIN" ]]; then
  echo "!! Missing nvcc: $NVCC_BIN" >&2
  exit 2
fi

echo ">> Copying csrc to isolated $WORK_SRC/csrc and applying A100 VNNI+H2D-core patches"
rm -rf "$WORK_SRC/csrc"
mkdir -p "$WORK_SRC" "$OUT_PKG/build"
cp -a "$SRC_PKG/csrc" "$WORK_SRC/csrc"
"$PYTHON" "$SCRIPT_DIR/patch_xiaotu_moe_zen4.py" --csrc-root "$WORK_SRC/csrc"
"$PYTHON" "$SCRIPT_DIR/patch_xiaotu_moe_zen4.py" --csrc-root "$WORK_SRC/csrc" --check

for pyf in __init__.py loader.py gpu_prefill_bridge.py gpu_prefill.py; do
  if [[ -f "$SRC_PKG/$pyf" ]]; then
    cp -f "$SRC_PKG/$pyf" "$OUT_PKG/$pyf"
  fi
done

PY_INC="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
PY_EXT="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
PYBIND11_INC="$("$PYTHON" -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "include"))')"

CUDART_INC="$CUDA_ROOT/include"
CUDART_LIBDIR=""
CUDART_SONAME=""
for libdir in "$CUDA_ROOT/lib64" "$CUDA_ROOT/lib"; do
  if [[ -e "$libdir/libcudart.so" ]]; then
    CUDART_LIBDIR="$libdir"; CUDART_SONAME="libcudart.so"; break
  fi
  for f in "$libdir"/libcudart.so.*; do
    if [[ -e "$f" ]]; then
      CUDART_LIBDIR="$libdir"; CUDART_SONAME="$(basename "$f")"; break
    fi
  done
  [[ -n "$CUDART_SONAME" ]] && break
done
if [[ -z "$CUDART_SONAME" ]]; then
  echo "!! libcudart not found under $CUDA_ROOT" >&2
  exit 2
fi

DRV_LIBDIR=""
DRV_SONAME=""
for d in /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib; do
  if [[ -e "$d/libcuda.so.1" ]]; then DRV_LIBDIR="$d"; DRV_SONAME="libcuda.so.1"; break; fi
  if [[ -e "$d/libcuda.so" ]]; then DRV_LIBDIR="$d"; DRV_SONAME="libcuda.so"; break; fi
done
if [[ -z "$DRV_SONAME" ]]; then
  echo "!! libcuda not found" >&2
  exit 2
fi

OBJ4="${TMPDIR:-/tmp}/moe4_smallm_zen4_$$.o"
trap 'rm -f "$OBJ4"' EXIT
echo ">> Compiling moe4_smallm.cu for SM80 using $NVCC_BIN (-ccbin $NVCC_HOST_CXX)"
"$NVCC_BIN" -ccbin "$NVCC_HOST_CXX" -c -O3 -Xcompiler -fPIC \
  -gencode "arch=compute_80,code=sm_80" \
  -gencode "arch=compute_80,code=compute_80" \
  "$WORK_SRC/csrc/moe4_smallm.cu" -o "$OBJ4"

COMMON="-std=c++17 -shared -fPIC -O3 -ffast-math -fno-finite-math-only -march=znver4 -mtune=znver4"
CUDA_FLAGS=(
  -I"$CUDART_INC" -L"$CUDART_LIBDIR"
  -Wl,--no-as-needed -l:"$CUDART_SONAME" -Wl,--as-needed
  -Wl,-rpath,"$CUDART_LIBDIR"
  -L"$DRV_LIBDIR" -Wl,--no-as-needed -l:"$DRV_SONAME" -Wl,--as-needed
  -DXIAOTU_MOE_WITH_MOE4=1
)

echo ">> CXX: $($CXX_BIN --version | head -n1)"
echo ">> FLAGS: $COMMON"

VARIANTS=(
  "avx512_bf16_vbmi|"
  "avx512_bf16_vbmi_base|-DXIAOTU_MOE_FORCE_PACKED4_BASE=1"
  "avx512_bf16_vbmi_pf16|-DXIAOTU_MOE_PF_DIST=16"
  "avx512_bf16_vbmi_mr4nr4|-DXIAOTU_MOE_GEMM_MR=4 -DXIAOTU_MOE_GEMM_NR_CT=4"
)

for entry in "${VARIANTS[@]}"; do
  name="${entry%%|*}"
  extra="${entry#*|}"
  if [[ -n "$ONLY" && " $ONLY " != *" $name "* ]]; then
    continue
  fi
  mod="_xiaotu_moe_C_${name}"
  out="$OUT_PKG/build/${mod}${PY_EXT}"
  echo ">> Building [$name] -> $out"
  # shellcheck disable=SC2086
  "$CXX_BIN" $COMMON $extra \
    -DXIAOTU_MOE_MODULE_NAME="$mod" \
    -I"$PY_INC" -I"$PYBIND11_INC" -I"$WORK_SRC/csrc" \
    "${CUDA_FLAGS[@]}" \
    "$WORK_SRC/csrc/python_binding/binding.cpp" "$OBJ4" \
    -o "$out"

  # Mechanical checks without SIGPIPE under pipefail
  _nm_out="$(nm "$out" 2>/dev/null || true)"
  case "$_nm_out" in
    *moe4_smallm_gu*) ;;
    *) echo "!! Missing moe4_smallm symbols in $out" >&2; exit 5 ;;
  esac
  _gcc_str="$(strings "$out" 2>/dev/null || true)"
  case "$_gcc_str" in
    *cpu_prefill_ptrs*) ;;
    *) echo "!! Missing cpu_prefill_ptrs binding in $out" >&2; exit 5 ;;
  esac
  case "$_gcc_str" in
    *"16.2.0"*) ;;
    *) echo "!! Expected GCC 16.2.0 tag in $out" >&2; exit 6 ;;
  esac
done

echo ">> Zen4 xiaotu_moe build complete:"
ls -lh "$OUT_PKG/build"/_xiaotu_moe_C*"${PY_EXT}"
