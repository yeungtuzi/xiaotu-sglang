#!/usr/bin/env python3
"""融合版 fp8 MoE GEMM v2：K 循环内用 **uint8 指数差 + uint16 成对表** 解包。

相对 v1（`moe_fp8_folded.py`）的改动：
  * v1 每个权重都要读一个 float32 的 fold 值（4 字节/权重，比 fp4 的 0.5 字节大 8 倍）；
  * v2 改成每 **32 个权重**只读 1 个 uint8 指数差 `d = m_n - s`（0.03 字节/权重），
    再用 `PAIR[d][byte]`（int32 表，一次查表得两个 fp8 字节）直接写 shared 的 uint16 视图；
  * 解包循环写成 `T.Parallel(bn, bk//32, 16)`（group, kh）——全部仿射索引，
    避开此前 `kk//32` 这种非仿射索引导致的编译失败。

用法：MUSA_VISIBLE_DEVICES=1 python3 moe_fp8_fused_v2.py --dev 0
"""
import argparse
import time

import torch

LUT_VALS = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]


def deq_ref(w_packed, w_scale):
    lut = torch.tensor(LUT_VALS, dtype=torch.float32, device=w_packed.device)
    lo = (w_packed & 0xF).long()
    hi = (w_packed >> 4).long()
    n, kh = w_packed.shape
    out = torch.empty((n, kh * 2), dtype=torch.float32, device=w_packed.device)
    out[:, 0::2] = lut[lo]
    out[:, 1::2] = lut[hi]
    sc = (w_scale.to(torch.int32) << 23).view(torch.float32)
    return out * sc.repeat_interleave(32, dim=-1)[:, : out.shape[1]]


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

    m_n = w_scale.reshape(E * N, -1).amax(dim=-1)                     # uint8 [E*N]
    dtab = (m_n.unsqueeze(-1).to(torch.int32)
            - w_scale.reshape(E * N, -1).to(torch.int32)).to(torch.uint8).contiguous()
    col_scale = torch.pow(
        torch.tensor(2.0, device="musa"), (m_n.float() - 127.0)
    ).to(torch.float32)

    lut = torch.tensor(LUT_VALS, dtype=torch.float32, device="musa")
    pair = torch.zeros((16, 256), dtype=torch.int32, device="musa")
    rows = []
    for d in range(16):
        b8 = (lut * (2.0 ** (-d))).to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int64).cpu().tolist()
        rows.append(b8)
    for d in range(16):
        b8 = rows[d]
        for byte in range(256):
            pair[d, byte] = int(b8[byte & 15]) | (int(b8[byte >> 4]) << 8)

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
            D: T.Tensor((M // R, N, K // 32), "uint8"),
            PAIR: T.Tensor((16, 256), "int32"),
            ColScale: T.Tensor((M // R, N), "float32"),
            C: T.Tensor((M, N), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
                As = T.alloc_shared((bm, bk), "float8_e4m3fn")
                Bs8 = T.alloc_shared((bn, bk), "float8_e4m3fn")
                As_ = T.alloc_shared((bm,), "float32")
                Cs = T.alloc_shared((bn,), "float32")
                Cl = T.alloc_fragment((bm, bn), "float32")
                T.clear(Cl)
                e = (by * bm) // R
                ng = bk // 32
                for i in T.Parallel(bm):
                    As_[i] = Ascale[by * bm + i]
                for n in T.Parallel(bn):
                    Cs[n] = ColScale[e, bx * bn + n]
                for k in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                    T.copy(A8[by * bm, k * bk], As)
                    for n, g, kh in T.Parallel(bn, ng, 16):
                        row = bx * bn + n
                        v = PAIR[
                            D[e, row, k * ng + g],
                            W[e, row, k * (bk // 2) + g * 16 + kh],
                        ]
                        Bs8[n, (g * 16 + kh) * 2] = T.reinterpret(
                            "float8_e4m3fn", T.Cast("uint8", v & 255)
                        )
                        Bs8[n, (g * 16 + kh) * 2 + 1] = T.reinterpret(
                            "float8_e4m3fn", T.Cast("uint8", (v >> 8) & 255)
                        )
                    T.gemm(As, Bs8, Cl, transpose_B=True)
                for i, j in T.Parallel(bm, bn):
                    Cl[i, j] = Cl[i, j] * As_[i] * Cs[j]
                T.copy(Cl, C[by * bm, bx * bn])

        return main

    NE = 8
    ref = torch.zeros((NE * R, N), dtype=torch.float32, device="musa")
    for e in range(NE):
        wref = deq_ref(w_packed[e], w_scale[e])
        ref[e * R : (e + 1) * R] = xr[e * R : (e + 1) * R] @ wref.T

    for bm, bn, bk, st, th in ((128, 128, 128, 3, 256), (128, 256, 128, 3, 256),
                               (128, 128, 64, 3, 256)):
        try:
            kern = build(M, N, K, R, bm, bn, bk, st, th)
            c = torch.empty((M, N), dtype=torch.bfloat16, device="musa")
            kern(x8, ascale, w_packed, dtab.view(E, N, K // 32), pair,
                 col_scale.view(E, N), c)
            torch.musa.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                kern(x8, ascale, w_packed, dtab.view(E, N, K // 32), pair,
                     col_scale.view(E, N), c)
            torch.musa.synchronize()
            ms = (time.perf_counter() - t0) / 10 * 1e3
            got = c.float()[: NE * R]
            err = (got - ref).abs().max().item()
            rel = err / ref.abs().max().item()
            print(f"  BM{bm}/BN{bn}/BK{bk}: {ms:7.2f} ms  {flops/ms/1e9:6.1f} TFLOPS  rel={rel:.3e}")
        except Exception as ex:
            print(f"  BM{bm}/BN{bn}/BK{bk}: FAIL {type(ex).__name__}: {str(ex)[:140]}")


if __name__ == "__main__":
    main()
