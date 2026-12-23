#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MUSA_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$MUSA_ROOT/.." && pwd)"

if [ -z "${MUSA_HOME:-}" ]; then
    if [ -d /opt/musa-sglang/usr/local/musa-5.2.0 ]; then
        export MUSA_HOME=/opt/musa-sglang/usr/local/musa-5.2.0
    elif [ -d /opt/musa52/musa ]; then
        export MUSA_HOME=/opt/musa52/musa
    elif [ -d /usr/local/musa ]; then
        export MUSA_HOME=/usr/local/musa
    fi
fi
export PATH="${MUSA_HOME:+$MUSA_HOME/bin:}$PATH"

detect_arch() {
    if [ -n "${MUSA_OFFLOAD_ARCH:-}" ]; then
        echo "$MUSA_OFFLOAD_ARCH"
        return 0
    fi
    local py="${PYTHON:-python3}"
    local cap
    cap=$("$py" - <<'PY' 2>/dev/null || true
import torch
try:
    import torch_musa  # noqa: F401
except Exception:
    pass
if hasattr(torch, "musa") and torch.musa.is_available():
    maj, min_ = torch.musa.get_device_capability(0)
    print(f"mp_{int(maj)}{int(min_)}")
PY
)
    if [ -n "$cap" ]; then
        echo "$cap"
        return 0
    fi
    if [ "$(uname -m)" = "aarch64" ]; then
        echo "mp_22"
    else
        echo "mp_31"
    fi
}

ARCH="$(detect_arch)"
export MUSA_OFFLOAD_ARCH="$ARCH"
export QFNMX_SO_DIR="${QFNMX_SO_DIR:-$REPO_ROOT/build_musa_${ARCH}_so}"
mkdir -p "$QFNMX_SO_DIR"

HOST_ARCH="$(uname -m)"
MCC_SHIM_FLAGS=()
if [ "$HOST_ARCH" = "aarch64" ]; then
    SHIM_DIR="${MUSA_SHIM_DIR:-/opt/musa-shim}"
    if [ -d "$SHIM_DIR" ]; then
        MCC_SHIM_FLAGS=(-isystem "$SHIM_DIR")
    fi
fi

SUMMARY=()
PASS_COUNT=0
FAIL_COUNT=0

compile_mu() {
    local rel_src="$1"
    local out_name="$2"
    shift 2
    local extra_flags=("$@")
    local src="$MUSA_ROOT/$rel_src"
    if [ ! -f "$src" ] && [ -f "$REPO_ROOT/$rel_src" ]; then
        src="$REPO_ROOT/$rel_src"
    fi
    local out="$QFNMX_SO_DIR/$out_name"
    local log_file="$QFNMX_SO_DIR/${out_name}.build.log"

    if [ ! -f "$src" ]; then
        SUMMARY+=("MISSING | $rel_src -> $out_name | source file not found")
        FAIL_COUNT=$((FAIL_COUNT + 1))
        return 0
    fi

    echo "[build_musa_so] ($ARCH/$HOST_ARCH) $rel_src -> $out_name"
    if "$MUSA_HOME/bin/mcc" -O3 -std=c++17 -fPIC -shared \
        --offload-arch="$ARCH" \
        "${MCC_SHIM_FLAGS[@]}" \
        -I"$MUSA_HOME/include" \
        "${extra_flags[@]}" \
        "$src" \
        -L"$MUSA_HOME/lib" -Wl,-rpath,"$MUSA_HOME/lib" \
        -lmusart -lmusa \
        -o "$out" >"$log_file" 2>&1; then
        local sz
        sz=$(stat -c %s "$out" 2>/dev/null || echo 0)
        SUMMARY+=("PASS    | $rel_src -> $out_name | ${sz} bytes")
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        local reason
        reason=$(grep -E "error:|fatal error:|cannot|undefined|unsupported" "$log_file" | head -n 2 | tr '\n' ' ')
        [ -z "$reason" ] && reason=$(head -n 2 "$log_file" | tr '\n' ' ')
        SUMMARY+=("FAIL    | $rel_src -> $out_name | $reason")
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

compile_c_arena() {
    local rel_src="patches/musa_graph_alloc/arena_alloc.c"
    local out_name="libmusa_graph_arena.so"
    local src="$MUSA_ROOT/$rel_src"
    if [ ! -f "$src" ] && [ -f "$REPO_ROOT/$rel_src" ]; then
        src="$REPO_ROOT/$rel_src"
    fi
    local out="$QFNMX_SO_DIR/$out_name"
    local log_file="$QFNMX_SO_DIR/${out_name}.build.log"

    echo "[build_musa_so] (host gcc) $rel_src -> $out_name"
    if gcc -O2 -shared -fPIC \
        -I"$MUSA_HOME/include" \
        "$src" \
        -L"$MUSA_HOME/lib" -Wl,-rpath,"$MUSA_HOME/lib" \
        -lmusart -ldl \
        -o "$out" >"$log_file" 2>&1; then
        local sz
        sz=$(stat -c %s "$out" 2>/dev/null || echo 0)
        SUMMARY+=("PASS    | $rel_src -> $out_name | ${sz} bytes")
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        local reason
        reason=$(head -n 2 "$log_file" | tr '\n' ' ')
        SUMMARY+=("FAIL    | $rel_src -> $out_name | $reason")
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

# Portable MUSA kernels (mp_22 M1000 + mp_31 S5000)
compile_mu "tools/csrc/musa_nvfp4_moe.mu"           "libmusa_nvfp4_moe.so"
compile_mu "tools/csrc/mp31_qsa_paged_decode.mu"     "libmp31_qsa_paged_decode.so"
compile_mu "dev-docs/repro/ar_cpp/qfnmx_empty.mu"    "libqfnmx_empty.so"
compile_mu "dev-docs/repro/ar_cpp/qfnmx_gdn_conv.mu" "libqfnmx_gdn_conv.so"
compile_mu "dev-docs/repro/ar_cpp/qfnmx_hc.mu"       "libqfnmx_hc.so"
compile_mu "dev-docs/repro/ar_cpp/qfnmx_moe.mu"      "libqfnmx_moe.so"
compile_mu "dev-docs/repro/ar_cpp/qfnmx_qsa2.mu"     "libqfnmx_qsa2.so"
compile_mu "probe/mp31_bf16_gemv.mu"                 "libmp31_bf16_gemv.so"
compile_mu "probe/mp31_hc_fused.mu"                  "libmp31_hc_fused.so"
compile_mu "probe/mp31_mxfp4_moe_v4.mu"              "libmp31_mxfp4_moe_v4.so"
compile_mu "tools/csrc/mp31_mxfp4_moe.mu"            "_mp31_mxfp4_moe.so"
compile_mu "probe/mp31_fp8_gemv.mu"                  "libmp31_fp8_gemv.so"
compile_c_arena

# S5000 (mp_31) only targets
if [ "$ARCH" = "mp_31" ]; then
    if [ -d /opt/sglk/third_party/mutlass/include ]; then
        compile_mu "tools/csrc/mp31_fp8_block_gemm.mu" "_mp31_fp8_block_gemm.so" \
            -I"$MUSA_ROOT/tools/csrc" \
            -I/opt/sglk/third_party/mutlass/include \
            -I/opt/sglk/third_party/mutlass/tools/util/include
    else
        SUMMARY+=("SKIP    | tools/csrc/mp31_fp8_block_gemm.mu | MUTLASS include dir /opt/sglk/third_party/mutlass/include not found")
    fi
    MCCL_INC="${MCCL_INC:-/opt/musa52/include}"
    MCCL_LIB="${MCCL_LIB:-/opt/musa52/lib}"
    if [ -f "$MCCL_LIB/libmccl.so" ] || [ -f "$MUSA_HOME/lib/libmccl.so" ]; then
        compile_mu "probe/qfnmx_lsa_ar.mu" "libqfnmx_lsa_ar.so" \
            -I"$MCCL_INC" -L"$MCCL_LIB" -Wl,-rpath,"$MCCL_LIB" -lmccl
    else
        SUMMARY+=("SKIP    | probe/qfnmx_lsa_ar.mu | libmccl.so not found")
    fi
else
    SUMMARY+=("SKIP    | tools/csrc/mp31_fp8_block_gemm.mu | $ARCH != mp_31 (S5000 MUTLASS TME/FP8 only)")
    SUMMARY+=("SKIP    | probe/qfnmx_lsa_ar.mu | $ARCH != mp_31 (S5000 multi-GPU MCCL LSA only)")
fi

echo ""
echo "================ MUSA ($ARCH) BUILD SUMMARY ================"
for line in "${SUMMARY[@]}"; do
    echo "$line"
done
echo "-------------------------------------------------------------"
echo "PASS=$PASS_COUNT  FAIL=$FAIL_COUNT  SO_DIR=$QFNMX_SO_DIR"
ls -lh "$QFNMX_SO_DIR"/*.so 2>/dev/null || true
exit "$FAIL_COUNT"
