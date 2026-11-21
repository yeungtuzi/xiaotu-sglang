#!/usr/bin/env python3
"""MXFP4 → bf16 解包（含 E8M0 尺度）的 TileLang micro-bench。

为什么单独做"解包"这一步：
  * fp8 计算路径对 **per-32 尺度** 的 MXFP4 权重不友好（尺度只能按 K 组乘到累加器上，
    实测 BK=32 的分组 gemm 只有 8–20 TFLOPS，见 moe_fp8_tilelang.py）；
  * 而 **bf16 的指数范围足够大，把 2^(s-127) 直接折进权重是无损的**
    （fp4 的 8 个幅值只有 3 位尾数，bf16 有 8 位指数）⇒ 解包成 bf16 之后
    就是一个**普通 bf16 GEMM**，可以用上 TileLang 的 92.8 TFLOPS（J23 实测）。
  * 所以关键是"解包这一步有多快"。权重每层每 rank 约 629 MB fp4 → 1.26 GB bf16，
    纯带宽下限约 1.9 GB / 1.5 TB/s ≈ 1.3 ms。

用法：MUSA_VISIBLE_DEVICES=1 python3 mxfp4_unpack_tilelang.py --dev 0
"""
import argparse
import time

import torch

LUT_VALS = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]


def ref_unpack(w_packed, w_scale):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--E", type=int, default=512)
    ap.add_argument("--N", type=int, default=1280)
    ap.add_argument("--K", type=int, default=2560)
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--bn", type=int, default=128)
    ap.add_argument("--bk", type=int, default=256)
    a = ap.parse_args()
    torch.musa.set_device(a.dev)

    import tilelang
    import tilelang.language as T

    E, N, K = a.E, a.N, a.K
    torch.manual_seed(0)
    w_packed = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device="musa")
    w_scale = torch.randint(120, 134, (E, N, K // 32), dtype=torch.uint8, device="musa")
    lut_t = torch.tensor(LUT_VALS, dtype=torch.float32, device="musa")

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def build(NB, KB, bn, bk, threads):
        @T.prim_func
        def main(
            W: T.Tensor((NB, K // 2), "uint8"),
            S: T.Tensor((NB, K // 32), "uint8"),
            LUT: T.Tensor((16,), "float32"),
            O: T.Tensor((NB, K), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(NB, bn), K // bk, threads=threads) as (bx, bk_i):
                for i, j in T.Parallel(bn, bk // 2):
                    row = bx * bn + i
                    kk = bk_i * bk + 2 * j
                    packed = W[row, kk // 2]
                    # bk 是 32 的倍数 ⇒ 同一 (i, j) 的两个 nibble 落在同一尺度组内
                    sc = S[row, kk // 32]
                    scale = T.reinterpret(
                        "float32", T.shift_left(T.Cast("int32", sc), 23)
                    )
                    lo = T.Cast("int32", packed & 15)
                    hi = T.Cast("int32", packed >> 4)
                    O[row, kk] = T.Cast("bfloat16", LUT[lo] * scale)
                    O[row, kk + 1] = T.Cast("bfloat16", LUT[hi] * scale)

        return main

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def build_fast(NB, KB, bn, bk, per, threads):
        """每个线程串行处理 per 个打包字节（=2*per 个输出），并用纯算术解码替代 LUT gather。"""
        @T.prim_func
        def main(
            W: T.Tensor((NB, K // 2), "uint8"),
            S: T.Tensor((NB, K // 32), "uint8"),
            O: T.Tensor((NB, K), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(NB, bn), K // bk, threads=threads) as (bx, bk_i):
                for i, j in T.Parallel(bn, bk // (2 * per)):
                    row = bx * bn + i
                    for t in T.serial(per):
                        kb = bk_i * bk + (j * per + t) * 2
                        packed = W[row, kb // 2]
                        sc = S[row, kb // 32]
                        scale = T.reinterpret(
                            "float32", T.shift_left(T.Cast("int32", sc), 23)
                        )
                        for parity in T.serial(2):
                            nib = T.Cast(
                                "int32",
                                T.if_then_else(parity == 0, packed & 15, packed >> 4),
                            )
                            e = (nib >> 1) & 3
                            mm = nib & 1
                            sgn = (nib >> 3) & 1
                            mag = T.if_then_else(
                                e == 0,
                                T.float32(0.5) * T.Cast("float32", mm),
                                T.Cast("float32", T.shift_left(1, e - 1))
                                * (
                                    T.float32(1.0)
                                    + T.float32(0.5) * T.Cast("float32", mm)
                                ),
                            )
                            val = T.if_then_else(sgn == 1, -mag, mag)
                            O[row, kb + parity] = T.Cast("bfloat16", val * scale)

        return main

    rows = []
    for bn, bk, per, threads in ((128, 256, 8, 256), (128, 512, 16, 256), (64, 256, 8, 128)):
        try:
            kern = build_fast(E * N, K, bn, bk, per, threads)
            out = torch.empty((E * N, K), dtype=torch.bfloat16, device="musa")
            kern(w_packed.view(E * N, K // 2), w_scale.view(E * N, K // 32), out)
            torch.musa.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                kern(w_packed.view(E * N, K // 2), w_scale.view(E * N, K // 32), out)
            torch.musa.synchronize()
            ms = (time.perf_counter() - t0) / 10 * 1e3
            ref = ref_unpack(w_packed[0], w_scale[0])
            err = (out.view(E, N, K)[0].float() - ref.float()).abs().max().item()
            gb = (w_packed.numel() + out.numel() * 2) / 1e9
            rows.append((bn, bk, threads, ms, gb / (ms / 1e3), err))
            print(f"  fast bn{bn}/bk{bk}/per{per}/th{threads}: {ms:7.2f} ms  {gb/(ms/1e3):6.0f} GB/s  max_err={err:.3e}")
        except Exception as ex:
            print(f"  bn{bn}/bk{bk}/th{threads}: FAIL {type(ex).__name__}: {str(ex)[:120]}")

    print("\n=== 汇总（一层 MoE 权重解包：E*N=655360 行 × K=2560）===")
    for bn, bk, threads, ms, bw, err in rows:
        print(f"bn{bn}/bk{bk}  {ms:7.2f} ms  带宽 {bw:6.0f} GB/s  err={err:.2e}")


if __name__ == "__main__":
    main()
