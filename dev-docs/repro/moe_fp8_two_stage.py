#!/usr/bin/env python3
"""MoE 专家 GEMM 的 fp8 两段式：**快速解包(fp4→fp8, 尺度折叠) + 纯 fp8 gemm(BM128/BN256/BK128)**。

为什么分两段（而不是在 gemm 的 K 循环里解包）：
  * 在 gemm 内解包时，权重 tile 被每个 M 块重复解包（M=40960/128 = 320 次），
    而且 `T.Parallel` 解包会打断 Pipelined 的预取 ⇒ 实测只有 4–17 TFLOPS；
  * 分两段后：解包是纯带宽操作（读 629 MB fp4 + 写 1.26 GB fp8 ≈ 1.9 GB），
    gemm 则是**没有任何附加逻辑的纯 fp8 gemm**，可以吃满 194 TFLOPS 那一档。

尺度处理（用户口径：mxfp4→fp8 本身无损，偏差只来自 fp8 的取值范围）：
  * 每个 (expert, 输出通道) 行取 E8M0 最大值 m_n 作为该行的折叠基准，
    权重 fp8 = fp4幅值 × 2^(s - m_n) —— fp4 只有 3 位尾数，乘 2 的幂**只改指数不改尾数**；
  * 只有当 (s - m_n) 让幅值掉到 E4M3 下界（2^-9）以下时才会损失，这部分元素本身极小；
  * 收尾把 2^m_n 乘回输出列、把 per-token 量化尺度乘回输出行（两次廉价缩放）。

用法：MUSA_VISIBLE_DEVICES=1 python3 moe_fp8_two_stage.py --dev 0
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
    ap.add_argument("--rows-per-expert", type=int, default=80)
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

    m_n = w_scale.amax(dim=-1)                                     # [E, N] uint8
    fold = torch.pow(
        torch.tensor(2.0, device="musa"),
        (w_scale.to(torch.int32) - m_n.to(torch.int32).unsqueeze(-1)).float(),
    ).to(torch.float32)                                            # 2^(s-m_n)
    # E8M0 的偏置是 127：真值 = fp4 × 2^(s-127)，所以折叠基准是 2^(m_n-127)
    col_scale = torch.pow(
        torch.tensor(2.0, device="musa"), (m_n.float() - 127.0)
    ).to(torch.float32)

    amax = x.float().abs().amax(dim=-1).clamp_min(1e-8)
    ascale = (amax / 448.0).to(torch.float32)
    x8 = (x.float() / ascale[:, None]).to(torch.float8_e4m3fn)
    xr = x8.float() * ascale[:, None]

    def _dec(nib, f):
        """E2M1 nibble -> 数值 × 折叠系数（纯算术，无 LUT gather）。"""
        e = (nib >> 1) & 3
        mm = nib & 1
        sgn = (nib >> 3) & 1
        mag = T.if_then_else(
            e == 0,
            T.float32(0.5) * T.Cast("float32", mm),
            T.Cast("float32", T.shift_left(1, e - 1))
            * (T.float32(1.0) + T.float32(0.5) * T.Cast("float32", mm)),
        )
        return T.if_then_else(sgn == 1, -mag, mag) * f

    # ---------------- stage 1: 解包 fp4(+尺度折叠) -> fp8 ----------------
    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def build_unpack(NB, KB, bn, bk, threads):
        @T.prim_func
        def main(
            W: T.Tensor((NB, KB // 2), "uint8"),
            S: T.Tensor((NB, KB // 32), "uint8"),
            Mn: T.Tensor((NB,), "uint8"),
            PAIR: T.Tensor((16, 256), "int32"),
            O16: T.Tensor((NB, KB // 2), "uint16"),
        ):
            with T.Kernel(T.ceildiv(NB, bn), KB // bk, threads=threads) as (bx, bk_i):
                for i, j in T.Parallel(bn, bk // 2):
                    row = bx * bn + i
                    jj = bk_i * (bk // 2) + j
                    # d = m_n - s ∈ [0, 15]：该 32 元素组相对本行基准下降的指数步数
                    d = T.Cast("int32", Mn[row]) - T.Cast("int32", S[row, (2 * jj) // 32])
                    O16[row, jj] = T.Cast("uint16", PAIR[d, W[row, jj]])

        return main

    # ---------------- stage 2: 纯 fp8 gemm ----------------
    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def build_gemm(M, N, K, bm, bn, bk, stages, threads):
        @T.prim_func
        def main(
            A8: T.Tensor((M, K), "float8_e4m3fn"),
            Ascale: T.Tensor((M,), "float32"),
            W8: T.Tensor(((M // R) * N, K), "float8_e4m3fn"),
            ColScale: T.Tensor(((M // R) * N,), "float32"),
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
                    Cs[n] = ColScale[e * N + bx * bn + n]
                for k in T.Pipelined(K // bk, num_stages=stages):
                    T.copy(A8[by * bm, k * bk], As)
                    T.copy(W8[e * N + bx * bn, k * bk], Bs)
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

    lut_f = torch.tensor(LUT_VALS, dtype=torch.float32, device="musa")
    pair = torch.zeros((16, 256), dtype=torch.int32, device="musa")
    for d in range(16):
        vals = lut_f * (2.0 ** (-d))
        b8 = vals.to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int64)
        for byte in range(256):
            lo = int(byte & 15)
            hi = int(byte >> 4)
            pair[d, byte] = int(b8[lo].item()) | (int(b8[hi].item()) << 8)
    m_flat = m_n.reshape(-1).contiguous()

    for bn, bk, threads in (
        (16, 2048, 256), (8, 4096, 256), (16, 4096, 256), (16, 2048, 128),
        (8, 2048, 128), (16, 2048, 512),
    ):
        try:
            up = build_unpack(E * N, K, bn, bk, threads)
            w8 = torch.empty((E, N, K), dtype=torch.float8_e4m3fn, device="musa")
            up(w_packed.view(E * N, K // 2), w_scale.view(E * N, K // 32), m_flat, pair,
               w8.view(torch.uint16).view(E * N, K // 2))
            torch.musa.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                up(w_packed.view(E * N, K // 2), w_scale.view(E * N, K // 32), m_flat, pair,
                   w8.view(torch.uint16).view(E * N, K // 2))
            torch.musa.synchronize()
            up_ms = (time.perf_counter() - t0) / 5 * 1e3
            gb = (w_packed.numel() + w8.numel()) / 1e9
            wref = dequant_ref(w_packed[0], w_scale[0])
            got8 = w8[0].float() * col_scale[0][:, None]
            err8 = (got8 - wref).abs().max().item()
            rel8 = err8 / wref.abs().max().item()
            print(f"  unpack bn{bn}/bk{bk}: {up_ms:6.2f} ms  {gb/(up_ms/1e3):5.0f} GB/s  "
                  f"权重还原 rel={rel8:.2e}")
        except Exception as ex:
            print(f"  unpack bn{bn}/bk{bk}: FAIL {type(ex).__name__}: {str(ex)[:120]}")
            continue
        for bm, bng, bkg, st, th in ((128, 256, 128, 3, 256), (128, 128, 128, 3, 256)):
            try:
                kern = build_gemm(M, N, K, bm, bng, bkg, st, th)
                c = torch.empty((M, N), dtype=torch.bfloat16, device="musa")
                kern(x8, ascale, w8.view(E * N, K), col_scale.view(E * N), c)
                torch.musa.synchronize()
                t0 = time.perf_counter()
                for _ in range(10):
                    kern(x8, ascale, w8.view(E * N, K), col_scale.view(E * N), c)
                torch.musa.synchronize()
                g_ms = (time.perf_counter() - t0) / 10 * 1e3
                got = c.float()[: NE * R]
                err = (got - ref).abs().max().item()
                rel = err / ref.abs().max().item()
                tot = up_ms + g_ms
                print(f"    gemm BM{bm}/BN{bng}/BK{bkg}: {g_ms:6.2f} ms  {flops/g_ms/1e9:6.1f} TFLOPS  "
                      f"rel={rel:.2e}  两段合计 {tot:6.2f} ms/层")
            except Exception as ex:
                print(f"    gemm BM{bm}/BN{bng}/BK{bkg}: FAIL {type(ex).__name__}: {str(ex)[:110]}")


if __name__ == "__main__":
    main()
