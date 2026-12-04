#!/bin/bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env_m1000.sh"

mkdir -p "$QFNMX_SO_DIR"

SUMMARY=()
PASS_COUNT=0
FAIL_COUNT=0

compile_mu() {
    local rel_src="$1"
    local out_name="$2"
    local src="$XIAOTU_SGLANG_ROOT/$rel_src"
    local out="$QFNMX_SO_DIR/$out_name"
    local log_file="$QFNMX_SO_DIR/${out_name}.build.log"

    if [ ! -f "$src" ]; then
        SUMMARY+=("MISSING | $rel_src -> $out_name | source file not found")
        FAIL_COUNT=$((FAIL_COUNT + 1))
        return 0
    fi

    echo "[build_m1000] Compiling $rel_src -> $out_name (--offload-arch=$M1000_OFFLOAD_ARCH)"
    if mcc -O3 -std=c++17 -fPIC -shared \
        --offload-arch="$M1000_OFFLOAD_ARCH" \
        -isystem "$MUSA_SHIM_DIR" \
        -I"$MUSA_HOME/include" \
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
    local src="$XIAOTU_SGLANG_ROOT/$rel_src"
    local out="$QFNMX_SO_DIR/$out_name"
    local log_file="$QFNMX_SO_DIR/${out_name}.build.log"

    echo "[build_m1000] Compiling $rel_src -> $out_name (host gcc)"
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

SUMMARY+=("SKIP    | tools/csrc/mp31_fp8_block_gemm.mu | S5000 mp_31-only (MUTLASS TME/FP8 tensor core kernel)")
SUMMARY+=("SKIP    | probe/qfnmx_lsa_ar.mu | S5000 multi-GPU MCCL 2.4.0 LSA only (M1000 is single-GPU SoC with libmccl 2.11.4)")

echo ""
echo "================ M1000 (mp_22) BUILD SUMMARY ================"
for line in "${SUMMARY[@]}"; do
    echo "$line"
done
echo "-------------------------------------------------------------"
echo "PASS=$PASS_COUNT  FAIL=$FAIL_COUNT  SO_DIR=$QFNMX_SO_DIR"
ls -lh "$QFNMX_SO_DIR"/*.so 2>/dev/null || true
