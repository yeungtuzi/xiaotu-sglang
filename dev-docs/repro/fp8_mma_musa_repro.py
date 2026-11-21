#!/usr/bin/env python3
"""Triton-MUSA fp8 GEMM 性能缺陷复现脚本（对照 TileLang）。

用法：
    python fp8_mma_musa_repro.py            # 4096^3
    python fp8_mma_musa_repro.py --M 8192   # 自定义

输出：环境信息 + 正确性 + Triton(fp16/fp8) / TileLang(fp16/fp8) 的 TFLOPS 对比。
预期（正常实现，MTT S5000）：fp16 ≈ 100-160，fp8 ≈ 200-280 TFLOPS。
实际：Triton fp8 只有 0.5-4 TFLOPS（慢 100-500×），TileLang fp8 正常。
"""
import argparse
import os
import platform
import subprocess
import sys
import time


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:
        return f"<{e}>"


def dump_env():
    print("=" * 78)
    print("环境")
    print("=" * 78)
    print("OS          :", platform.platform())
    print("kernel      :", sh("uname -r"))
    print("python      :", sys.version.split()[0])
    try:
        import torch

        print("torch       :", torch.__version__)
        try:
            import torch_musa

            print("torch_musa  :", torch_musa.__version__)
        except Exception as e:
            print("torch_musa  : <missing>", e)
    except Exception as e:
        print("torch       : <missing>", e)
    try:
        import triton

        print("triton      :", triton.__version__, "(", os.path.dirname(triton.__file__), ")")
        from triton.backends.mtgpu.compiler import MUSAOptions

        print("mtgpu opts  : supported_fp8_dtypes=", getattr(MUSAOptions, "supported_fp8_dtypes", "?"))
    except Exception as e:
        print("triton      : <missing>", e)
    try:
        import tilelang

        print("tilelang    :", tilelang.__version__)
    except Exception as e:
        print("tilelang    : <missing>", e)
    print("musa sdk    :", sh("ls -d /usr/local/musa-* 2>/dev/null | tr '\\n' ' '"))
    print("driver      :", sh("mthreads-gmi | grep -m1 'Driver Version'"))
    print("gpu         :", sh("mthreads-gmi | grep -m1 'MTT'"))
    print("docker img  :", os.environ.get("IMAGE_NAME") or sh("cat /etc/hostname"))
    try:
        import triton

        tgt = triton.runtime.driver.active.get_current_target()
        print("target      :", tgt)
    except Exception as e:
        print("target      : <err>", e)
    print()


# ---------------------------------------------------------------- Triton
import triton
import triton.language as tl


@triton.jit
def _triton_mm(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    om = pid_m * BM + tl.arange(0, BM)
    on = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        ok = k0 + tl.arange(0, BK)
        a = tl.load(A + om[:, None] * K + ok[None, :])
        b = tl.load(B + ok[:, None] * N + on[None, :])
        acc += tl.dot(a, b)
    tl.store(C + om[:, None] * N + on[None, :], acc)


def triton_bench(M, N, K, BM, BN, BK, fp8, reps=10):
    import torch

    dt = torch.float8_e4m3fn if fp8 else torch.float16
    A = (torch.randn(M, K, device="musa") * 0.1).to(dt)
    B = (torch.randn(K, N, device="musa") * 0.1).to(dt)
    C = torch.zeros(M, N, device="musa", dtype=torch.float32)
    grid = (M // BM, N // BN)
    fn = lambda: _triton_mm[grid](A, B, C, M, N, K, BM, BN, BK)
    fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / reps * 1e3
    return 2 * M * N * K / ms / 1e9, ms, (A, B, C)


def triton_correct(M=512, N=512, K=512, fp8=True):
    """验证 Triton 的 dot 数值是否正确（排除"结果错"的可能）。"""
    import torch

    dt = torch.float8_e4m3fn
    A = (torch.randn(M, K, device="musa") * 0.1).to(dt)
    B = (torch.randn(K, N, device="musa") * 0.1).to(dt)
    C = torch.zeros(M, N, device="musa", dtype=torch.float32)
    _triton_mm[(M // 64, N // 64)](A, B, C, M, N, K, 64, 64, 64)
    torch.musa.synchronize()
    ref = A.float() @ B.float()
    return float((C - ref).abs().max() / ref.abs().max())


# -------------------------------------------------------------- TileLang
def tilelang_bench(M, N, K, BM, BN, BK, fp8, reps=10):
    import torch
    import tilelang
    import tilelang.language as T

    dtype = "float8_e4m3fn" if fp8 else "float16"

    @tilelang.jit
    def matmul(M, N, K, bm, bn, bk, dt, threads=128, stages=2):
        @T.prim_func
        def main(A: T.Tensor((M, K), dt), B: T.Tensor((K, N), dt), C: T.Tensor((M, N), "float32")):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
                As = T.alloc_shared((bm, bk), dt)
                Bs = T.alloc_shared((bk, bn), dt)
                Cl = T.alloc_fragment((bm, bn), "float")
                T.clear(Cl)
                for k in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                    T.copy(A[by * bm, k * bk], As)
                    T.copy(B[k * bk, bx * bn], Bs)
                    T.gemm(As, Bs, Cl)
                T.copy(Cl, C[by * bm, bx * bn])

        return main

    kern = matmul(M, N, K, BM, BN, BK, dtype)
    tdt = torch.float8_e4m3fn if fp8 else torch.float16
    A = (torch.randn(M, K, device="musa") * 0.1).to(tdt)
    B = (torch.randn(K, N, device="musa") * 0.1).to(tdt)
    C = torch.zeros(M, N, device="musa", dtype=torch.float32)
    kern(A, B, C)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        kern(A, B, C)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / reps * 1e3
    return 2 * M * N * K / ms / 1e9, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=4096)
    ap.add_argument("--N", type=int, default=4096)
    ap.add_argument("--K", type=int, default=4096)
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()
    M, N, K = args.M, args.N, args.K

    dump_env()
    print("=" * 78)
    print(f"GEMM {M}x{N}x{K}（预转换操作数，kernel 内不做类型转换）")
    print("=" * 78)

    try:
        err = triton_correct()
        print(f"[正确性] Triton fp8 dot rel_err = {err:.3e}  (0 表示数值正确)")
    except Exception as e:
        print("[正确性] Triton fp8 dot 失败:", type(e).__name__, str(e)[:120])

    tiles = [(128, 128, 64), (128, 256, 64), (256, 128, 64)]
    print("\n-- Triton --")
    for bm, bn, bk in tiles:
        for fp8 in (False, True):
            tag = "fp8 " if fp8 else "fp16"
            try:
                tf, ms, _ = triton_bench(M, N, K, bm, bn, bk, fp8, args.reps)
                print(f"  {tag} tile={bm}x{bn}x{bk}: {ms:8.2f} ms  {tf:8.1f} TFLOPS")
            except Exception as e:
                print(f"  {tag} tile={bm}x{bn}x{bk}: FAIL {type(e).__name__}: {str(e)[:80]}")

    print("\n-- TileLang --")
    for bm, bn, bk in tiles:
        for fp8 in (False, True):
            tag = "fp8 " if fp8 else "fp16"
            try:
                tf, ms = tilelang_bench(M, N, K, bm, bn, bk, fp8, args.reps)
                print(f"  {tag} tile={bm}x{bn}x{bk}: {ms:8.2f} ms  {tf:8.1f} TFLOPS")
            except Exception as e:
                print(f"  {tag} tile={bm}x{bn}x{bk}: FAIL {type(e).__name__}: {str(e)[:80]}")

    print("\n判定：若 Triton fp8 的 TFLOPS 比 TileLang fp8 低 1-2 个数量级，")
    print("      且 Triton fp8 dot 的 rel_err≈0（数值正确），则 bug 在 Triton-MUSA 的")
    print("      fp8 MMA lowering（生成的是标量/仿真路径而非 mma 指令）。")


if __name__ == "__main__":
    main()
