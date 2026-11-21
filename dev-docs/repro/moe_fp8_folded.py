#!/usr/bin/env python3
"""MoE 专家 GEMM：**寄存器内 LUT 反量化成 fp8** + 尺度折算到 fp8 指数字段（BK=128 纯 fp8 gemm）。

与 J24「尝试 A」的区别（正是用户指出的点）：
  * 尝试 A：解包结果写进 **shared 的 fp8 tile**，而每 32 个 K 一组的 E8M0 尺度
    乘在 **fp32 累加器**上 ⇒ gemm 只能按 BK=32 分组，80 次小 gemm + fragment 缩放，
    实测只有 8–20 TFLOPS，与 fp8 无关，纯属结构问题。
  * 本版：把尺度**折进 fp8 的指数字段**（权重是 fp4，幅值只有 3 位尾数；
    乘 2^n 只改指数不改尾数），因此：
      - gemm 可以用 **BK=128**（194 TFLOPS 的那档）；
      - 每个 (n, 行) 只需一个折叠基准 `m_n`（离线取该行 E8M0 最大值），
        **尺度差超过 E4M3 下界的元素才会掉精度**（fp4 幅值 0.5..6，E4M3 次正规到 2^-9）；
      - 收尾只有两次逐行/逐列缩放。

用法：MUSA_VISIBLE_DEVICES=1 python3 moe_fp8_folded.py --dev 0
"""
import argparse
import time

import torch

LUT_VALS = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]


def dequant_ref(w_packed, w_scale):
    lut = torch.tensor(LUT_VALS, dtype=torch.float32, device=w_packed.device)
    lo = (w_packed & 0xF).long()
    hi = (w_packed >> 4).long()
    n, kh = w_packed.shape
    out = torch.empty((n, kh * 2), dtype=torch.float32, device=w_packed.device)
    out[:, 0::2] = lut[lo]
    out[:, 1::2] = lut[hi]
    sc = (w_scale.to(torch.int32) << 23).view(torch.float32)
    sc = sc.repeat_interleave(32, dim=-1)[:, : out.shape[1]]
    return out * sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=40960)
    ap.add_argument("--N", type=int, default=1280)
    ap.add_argument("--K", type=int, default=2560)
    ap.add_argument("--rows-per-expert", type=int, default=128)
    ap.add_argument("--dev", type=int, default=0)
    a = ap.parse_args()
    torch.musa.set_device(a.dev)
    M, N, K, R = a.M, a.N, a.K, a.rows_per_expert
    E = M // R
    flops = 2 * M * N * K

    import tilelang
    import tilelang.language as T

    torch.manual_seed(0)
    x = (torch.randn(M, K, device="musa") * 0.05).to(torch.bfloat16)
    w_packed = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device="musa")
    w_scale = torch.randint(124, 128, (E, N, K // 32), dtype=torch.uint8, device="musa")
    lut_t = torch.tensor(LUT_VALS, dtype=torch.float32, device="musa")

    # 折叠基准 m_n：该 (expert, 输出通道) 行上 E8M0 的最大值（保证折进去不溢出）
    m_n = w_scale.amax(dim=-1)                                # [E, N] uint8
    # 折叠系数 = 2^(s - m_n)，离线算成 fp32 表 [E, N, K/32]
    fold = torch.pow(
        torch.tensor(2.0, device="musa"),
        (w_scale.to(torch.int32) - m_n.to(torch.int32).unsqueeze(-1)).float(),
    ).to(torch.float32)                                        # 2^(s-m_n)
    # E8M0 偏置 127：真值 = fp4 × 2^(s-127) ⇒ 折叠基准是 2^(m_n-127)
    col_scale = torch.pow(
        torch.tensor(2.0, device="musa"), (m_n.float() - 127.0)
    ).to(torch.float32)

    amax = x.float().abs().amax(dim=-1).clamp_min(1e-8)
    ascale = (amax / 448.0).to(torch.float32)
    x8 = (x.float() / ascale[:, None]).to(torch.float8_e4m3fn)
    xr = x8.float() * ascale[:, None]

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def build(M, N, K, R, bm, bn, bk, stages, threads):
        @T.prim_func
        def main(
            A8: T.Tensor((M, K), "float8_e4m3fn"),
            Ascale: T.Tensor((M,), "float32"),
            W: T.Tensor((M // R, N, K // 2), "uint8"),
            Fold: T.Tensor((M // R, N, K // 32), "float32"),
            ColScale: T.Tensor((M // R, N), "float32"),
            LUT: T.Tensor((16,), "float32"),
            C: T.Tensor((M, N), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
                As = T.alloc_shared((bm, bk), "float8_e4m3fn")
                Bs = T.alloc_shared((bn, bk), "float8_e4m3fn")
                As_ = T.alloc_shared((bm,), "float32")
                Cs = T.alloc_shared((bn,), "float32")
                Cl = T.alloc_fragment((bm, bn), "float32")
                T.clear(Cl)
                e = (by * bm) // R
                for i in T.Parallel(bm):
                    As_[i] = Ascale[by * bm + i]
                for n in T.Parallel(bn):
                    Cs[n] = ColScale[e, bx * bn + n]
                for k in T.Pipelined(K // bk, num_stages=stages):
                    T.copy(A8[by * bm, k * bk], As)
                    # 寄存器内 LUT 反量化 → fp8（尺度折进指数字段），写 shared 供 gemm
                    for n, kh in T.Parallel(bn, bk // 2):
                        packed = W[e, bx * bn + n, k * (bk // 2) + kh]
                        kk = 2 * kh
                        f = Fold[e, bx * bn + n, k * (bk // 32) + (kk // 32)]
                        lo = T.Cast("int32", packed & 15)
                        hi = T.Cast("int32", packed >> 4)
                        Bs[n, kk] = T.Cast("float8_e4m3fn", LUT[lo] * f)
                        Bs[n, kk + 1] = T.Cast("float8_e4m3fn", LUT[hi] * f)
                    T.gemm(As, Bs, Cl, transpose_B=True)
                for i, j in T.Parallel(bm, bn):
                    Cl[i, j] = Cl[i, j] * As_[i] * Cs[j]
                T.copy(Cl, C[by * bm, bx * bn])

        return main

    NE = 8
    ref = torch.zeros((NE * R, N), dtype=torch.float32, device="musa")
    for e in range(NE):
        wref_e = dequant_ref(w_packed[e], w_scale[e])
        ref[e * R : (e + 1) * R] = xr[e * R : (e + 1) * R] @ wref_e.T

    rows = []
    for bm, bn, bk, stages, threads in (
        (128, 256, 128, 3, 256),
        (128, 128, 128, 3, 256),
        (128, 256, 64, 3, 256),
        (64, 256, 128, 3, 256),
    ):
        try:
            kern = build(M, N, K, R, bm, bn, bk, stages, threads)
            c = torch.empty((M, N), dtype=torch.bfloat16, device="musa")
            kern(x8, ascale, w_packed, fold, col_scale, lut_t, c)
            torch.musa.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                kern(x8, ascale, w_packed, fold, col_scale, lut_t, c)
            torch.musa.synchronize()
            ms = (time.perf_counter() - t0) / 10 * 1e3
            got = c.float()[: NE * R]
            err = (got - ref).abs().max().item()
            rel = err / ref.abs().max().item()
            tf = flops / ms / 1e9
            rows.append((bm, bn, bk, ms, tf, err, rel))
            print(f"  BM{bm}/BN{bn}/BK{bk}: {ms:7.2f} ms  {tf:6.1f} TFLOPS  max_err={err:.3e} rel={rel:.3e}")
        except Exception as ex:
            print(f"  BM{bm}/BN{bn}/BK{bk}: FAIL {type(ex).__name__}: {str(ex)[:130]}")

    print("\n=== 汇总（寄存器内 fp8 反量化, M=40960 N=1280 K=2560）===")
    for bm, bn, bk, ms, tf, err, rel in rows:
        print(f"BM{bm}/BN{bn}/BK{bk}  {ms:7.2f} ms  {tf:6.1f} TFLOPS  rel={rel:.2e}")


if __name__ == "__main__":
    main()
