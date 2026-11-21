#!/usr/bin/env python3
"""MXFP4(W4A16) 单 GEMM 的 Triton vs TileLang micro-bench（MUSA S5000）。

目的：回答"我们的 MoE 里那段 `解包 fp4 + 乘 E8M0 尺度 + bf16 dot` 换成 TileLang
是否更快"。**只测这一条算子**，不含端到端、不含路由/对齐/Python 开销。

形状取真实 MoE 的展开规模：M = 40960（4096 token × topk 10）、N = 1280（本 rank 的
gate+up）、K = 2560。权重打包格式与 checkpoint 一致：每字节两个 E2M1 nibble
（低 nibble = 偶数 K），每 32 个 K 一组 E8M0 尺度。

用法（容器内，空闲卡）：
  MUSA_VISIBLE_DEVICES=1 python3 mxfp4_gemm_ab_musa.py [--M 40960] [--N 1280] [--K 2560]
"""
import argparse
import time

import torch

# Triton 的 JIT 在模块命名空间里解析 kernel 源码，`tl` 必须是模块级名字
try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover
    triton = None
    tl = None

LUT_VALS = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]


# ---------------------------------------------------------------- reference
def dequant_ref(w_packed: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """(E2M1 packed, E8M0 per-32) -> bf16 [N, K]."""
    lut = torch.tensor(LUT_VALS, dtype=torch.float32, device=w_packed.device)
    lo = (w_packed & 0xF).long()
    hi = (w_packed >> 4).long()
    n, kh = w_packed.shape
    out = torch.empty((n, kh * 2), dtype=torch.float32, device=w_packed.device)
    out[:, 0::2] = lut[lo]
    out[:, 1::2] = lut[hi]
    sc = (w_scale.to(torch.int32) << 23).view(torch.float32)
    sc = sc.repeat_interleave(32, dim=-1)[:, : out.shape[1]]
    return (out * sc).to(torch.bfloat16)


# ---------------------------------------------------------------- Triton
def bench_triton(a, w_packed, w_scale, bm=128, bn=32, bk=32, warps=8, stages=2):
    M, K = a.shape
    N = w_packed.shape[0]

    @triton.jit
    def kern(
        A, W, S, C, lut_ptr,
        M, N, K,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
    ):
        LUT = lut_ptr
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        # grouped ordering
        num_in_group = GROUP * num_pid_n
        gid = pid // num_in_group
        first_m = gid * GROUP
        gsize = tl.minimum(num_pid_m - first_m, GROUP)
        pid_m = first_m + (pid % num_in_group) // num_pid_n
        pid_n = (pid % num_in_group) % num_pid_n
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        lut = tl.load(LUT + tl.arange(0, 16))
        a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
        w_ptrs = W + offs_n[None, :] * (K // 2) + (offs_k[:, None] // 2)
        s_ptrs = S + offs_n[None, :] * tl.cdiv(K, 32) + (offs_k[:, None] // 32)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            a_t = tl.load(a_ptrs, mask=offs_m[:, None] < M, other=0.0)
            wv = tl.load(w_ptrs)
            sh = ((offs_k[:, None] + k) % 2) * 4
            wb = tl.load(lut + (((wv >> sh) & 0xF)).to(tl.int32))
            sc = tl.load(s_ptrs)
            sc = (sc.to(tl.int32) << 23).to(tl.float32, bitcast=True)
            wb = (wb * sc).to(tl.bfloat16)
            acc = tl.dot(a_t, wb, acc=acc)
            a_ptrs += BK
            w_ptrs += BK // 2
            s_ptrs += BK // 32
        offs_cm = pid_m * BM + tl.arange(0, BM)
        offs_cn = pid_n * BN + tl.arange(0, BN)
        tl.store(C + offs_cm[:, None] * N + offs_cn[None, :], acc.to(tl.bfloat16),
                 mask=offs_cm[:, None] < M)

    c = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
    lut_t = torch.tensor(LUT_VALS, dtype=torch.float32, device=a.device)
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    kern[grid](a, w_packed, w_scale, c, lut_t, M, N, K, BM=bm, BN=bn, BK=bk, GROUP=8,
               num_warps=warps, num_stages=stages)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        kern[grid](a, w_packed, w_scale, c, lut_t, M, N, K, BM=bm, BN=bn, BK=bk, GROUP=8,
                   num_warps=warps, num_stages=stages)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / 10 * 1e3
    return ms, c


# ---------------------------------------------------------------- TileLang
def bench_tilelang(a, w_packed, w_scale, bm=128, bn=128, bk=32, stages=3, threads=256):
    assert bk == 32, "解包版要求 bk == 32（一个尺度组）"
    import tilelang
    import tilelang.language as T

    M, K = a.shape
    N = w_packed.shape[0]
    KH = K // 2
    KS = K // 32
    lut_vals = LUT_VALS

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def build(M, N, K, bm, bn, bk, stages, threads):
        @T.prim_func
        def main(
            A: T.Tensor((M, K), "bfloat16"),
            W: T.Tensor((N, K // 2), "uint8"),
            S: T.Tensor((N, K // 32), "uint8"),
            C: T.Tensor((M, N), "bfloat16"),
            LUT: T.Tensor((16,), "float32"),
        ):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
                As = T.alloc_shared((bm, bk), "bfloat16")
                Ws = T.alloc_shared((bn, bk), "bfloat16")
                Cl = T.alloc_fragment((bm, bn), "float32")
                T.clear(Cl)
                for k in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                    T.copy(A[by * bm, k * bk], As)
                    # 解包：bk 固定为 32（= 一个 E8M0 尺度组），所以每个 k 步只有
                    # 一个尺度；按 (bn, bk//2) 循环、一次写偶/奇两列，避免
                    # T.Parallel(bn, bk) 里的非仿射索引（kk//2、kk%2）。
                    for n, kh in T.Parallel(bn, bk // 2):
                        packed = W[bx * bn + n, k * (bk // 2) + kh]
                        sc = S[bx * bn + n, k]
                        scale = T.reinterpret(
                            "float32", T.shift_left(T.Cast("int32", sc), 23)
                        )
                        # 用仓库里那张权威 LUT（含符号位）查表，避免自造公式出错
                        lo = T.Cast("int32", packed & 15)
                        hi = T.Cast("int32", packed >> 4)
                        Ws[n, 2 * kh] = T.Cast("bfloat16", LUT[lo] * scale)
                        Ws[n, 2 * kh + 1] = T.Cast("bfloat16", LUT[hi] * scale)
                    T.gemm(As, Ws, Cl, transpose_B=True)
                T.copy(Cl, C[by * bm, bx * bn])

        return main

    kern = build(M, N, K, bm, bn, bk, stages, threads)
    c = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
    lut_t = torch.tensor(LUT_VALS, dtype=torch.float32, device=a.device)
    kern(a, w_packed, w_scale, c, lut_t)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        kern(a, w_packed, w_scale, c, lut_t)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / 10 * 1e3
    return ms, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=40960)
    ap.add_argument("--N", type=int, default=1280)
    ap.add_argument("--K", type=int, default=2560)
    ap.add_argument("--dev", type=int, default=1)
    a = ap.parse_args()
    torch.musa.set_device(a.dev)
    M, N, K = a.M, a.N, a.K
    flops = 2 * M * N * K

    torch.manual_seed(0)
    x = (torch.randn(M, K, device="musa") * 0.05).to(torch.bfloat16)
    w_packed = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="musa")
    w_scale = torch.randint(120, 134, (N, K // 32), dtype=torch.uint8, device="musa")

    ref_w = dequant_ref(w_packed, w_scale)
    ref = (x.float() @ ref_w.float().T).to(torch.bfloat16)
    print(f"M={M} N={N} K={K}  FLOPs={flops/1e9:.1f} GFLOP")

    rows = []
    for tag, fn in (
        ("triton BM128/BN32/BK32", lambda: bench_triton(x, w_packed, w_scale)),
        ("triton BM128/BN64/BK32", lambda: bench_triton(x, w_packed, w_scale, bn=64)),
        ("tilelang BM128/BN128/BK32", lambda: bench_tilelang(x, w_packed, w_scale)),
        ("tilelang BM128/BN256/BK32", lambda: bench_tilelang(x, w_packed, w_scale, bn=256)),
        ("tilelang BM128/BN64/BK32", lambda: bench_tilelang(x, w_packed, w_scale, bn=64)),
        ("tilelang BM256/BN128/BK32", lambda: bench_tilelang(x, w_packed, w_scale, bm=256)),
        ("tilelang BM64/BN128/BK32", lambda: bench_tilelang(x, w_packed, w_scale, bm=64)),
    ):
        try:
            ms, c = fn()
            err = (c.float() - ref.float()).abs().max().item()
            tf = flops / ms / 1e9
            rows.append((tag, ms, tf, err))
            print(f"  {tag:28s} {ms:8.2f} ms  {tf:7.1f} TFLOPS  max_err={err:.3e}")
        except Exception as e:
            print(f"  {tag:28s} FAIL {type(e).__name__}: {str(e)[:120]}")

    print("\n=== 汇总 ===")
    for tag, ms, tf, err in rows:
        print(f"{tag:28s} {ms:8.2f} ms  {tf:7.1f} TFLOPS  err={err:.2e}")


if __name__ == "__main__":
    main()
