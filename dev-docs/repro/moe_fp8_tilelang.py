#!/usr/bin/env python3
"""MoE 专家 GEMM 的 fp8 TileLang 实现（micro-bench 版，含数值校验）。

思路（J23 台账定的口径）：
  * 权重 MXFP4 的 8 个幅值 (0,0.5,1,1.5,2,3,4,6) 在 E4M3 里**精确可表示**，
    所以解包成 fp8 是无损的；每 32 个 K 一组的 E8M0 尺度**不折进权重**，
    而是在 BLOCK_K=32 的累加器上按组乘（组内 gemm 保持纯 fp8）。
  * 激活按 per-token 量化成 fp8（与模型里 block-FP8 投影同一套口径），
    量化反尺度同样乘回累加器。

形状取真实 MoE 展开规模：M=40960（4096 token × topk 10，按 80 行/expert 切）、
N=1280、K=2560、E=512。

用法：MUSA_VISIBLE_DEVICES=1 python3 moe_fp8_tilelang.py --dev 0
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


def build_kernel(tilelang, bm, bn, stages, threads):
    import tilelang.language as T

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def build(M, N, K, rows_per_expert, bm, bn, stages, threads):
        @T.prim_func
        def main(
            A8: T.Tensor((M, K), "float8_e4m3fn"),      # 已 per-token 量化的激活
            Ascale: T.Tensor((M,), "float32"),          # 每行的量化反尺度
            W: T.Tensor((M // rows_per_expert, N, K // 2), "uint8"),
            S: T.Tensor((M // rows_per_expert, N, K // 32), "uint8"),
            LUT: T.Tensor((16,), "float32"),
            C: T.Tensor((M, N), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
                As = T.alloc_shared((bm, 32), "float8_e4m3fn")
                Bs = T.alloc_shared((bn, 32), "float8_e4m3fn")
                Ss = T.alloc_shared((bn,), "float32")
                As_ = T.alloc_shared((bm,), "float32")
                Tmp = T.alloc_fragment((bm, bn), "float32")
                Cl = T.alloc_fragment((bm, bn), "float32")
                T.clear(Cl)
                e = (by * bm) // rows_per_expert
                for k in T.Pipelined(K // 32, num_stages=stages):
                    T.copy(A8[by * bm, k * 32], As)
                    for i in T.Parallel(bm):
                        As_[i] = Ascale[by * bm + i]
                    for n, kh in T.Parallel(bn, 16):
                        packed = W[e, bx * bn + n, k * 16 + kh]
                        lo = T.Cast("int32", packed & 15)
                        hi = T.Cast("int32", packed >> 4)
                        Bs[n, 2 * kh] = T.Cast("float8_e4m3fn", LUT[lo])
                        Bs[n, 2 * kh + 1] = T.Cast("float8_e4m3fn", LUT[hi])
                    for n in T.Parallel(bn):
                        sc = S[e, bx * bn + n, k]
                        Ss[n] = T.reinterpret(
                            "float32", T.shift_left(T.Cast("int32", sc), 23)
                        )
                    T.clear(Tmp)
                    T.gemm(As, Bs, Tmp, transpose_B=True, clear_accum=True)
                    for i, j in T.Parallel(bm, bn):
                        Cl[i, j] += Tmp[i, j] * Ss[j] * As_[i]
                T.copy(Cl, C[by * bm, bx * bn])

        return main

    return build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=40960)
    ap.add_argument("--N", type=int, default=1280)
    ap.add_argument("--K", type=int, default=2560)
    ap.add_argument("--rows-per-expert", type=int, default=80)
    ap.add_argument("--dev", type=int, default=0)
    a = ap.parse_args()
    torch.musa.set_device(a.dev)
    M, N, K, R = a.M, a.N, a.K, a.rows_per_expert
    E = M // R
    flops = 2 * M * N * K

    import tilelang

    torch.manual_seed(0)
    x = (torch.randn(M, K, device="musa") * 0.05).to(torch.bfloat16)
    w_packed = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device="musa")
    w_scale = torch.randint(120, 134, (E, N, K // 32), dtype=torch.uint8, device="musa")

    # 激活 per-token fp8 量化
    amax = x.float().abs().amax(dim=-1).clamp_min(1e-8)
    ascale = (amax / 448.0).to(torch.float32)
    x8 = (x.float() / ascale[:, None]).to(torch.float8_e4m3fn)
    lut_t = torch.tensor(LUT_VALS, dtype=torch.float32, device="musa")

    # 参考：只取前 NE 个 expert 做逐段对照（省时间/显存，校验足够）
    NE = 8
    xr = x8.float() * ascale[:, None]
    ref = torch.zeros((NE * R, N), dtype=torch.float32, device="musa")
    for e in range(NE):
        wref_e = dequant_ref(w_packed[e], w_scale[e])          # [N, K] fp32
        ref[e * R : (e + 1) * R] = xr[e * R : (e + 1) * R] @ wref_e.T

    build = build_kernel(tilelang, 128, 256, 3, 256)
    rows = []
    for bm, bn, stages, threads in (
        (128, 256, 3, 256),
        (128, 128, 3, 256),
        (128, 256, 4, 256),
        (64, 256, 3, 128),
    ):
        try:
            kern = build(M, N, K, R, bm, bn, stages, threads)
            c = torch.empty((M, N), dtype=torch.bfloat16, device="musa")
            kern(x8, ascale, w_packed, w_scale, lut_t, c)
            torch.musa.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                kern(x8, ascale, w_packed, w_scale, lut_t, c)
            torch.musa.synchronize()
            ms = (time.perf_counter() - t0) / 10 * 1e3
            got = c.float()[: NE * R]
            err = (got - ref).abs().max().item()
            rel = err / ref.abs().max().item()
            tf = flops / ms / 1e9
            rows.append((bm, bn, stages, threads, ms, tf, err, rel))
            print(f"  BM{bm}/BN{bn}/st{stages}/th{threads}: {ms:7.2f} ms  {tf:6.1f} TFLOPS "
                  f"max_err={err:.3e} rel={rel:.3e}")
        except Exception as ex:
            print(f"  BM{bm}/BN{bn}/st{stages}/th{threads}: FAIL {type(ex).__name__}: {str(ex)[:140]}")

    print("\n=== 汇总（MoE 单 GEMM, M=40960 N=1280 K=2560）===")
    for bm, bn, stages, threads, ms, tf, err, rel in rows:
        print(f"BM{bm}/BN{bn}/st{stages}/th{threads}  {ms:7.2f} ms  {tf:6.1f} TFLOPS  rel={rel:.2e}")


if __name__ == "__main__":
    main()
