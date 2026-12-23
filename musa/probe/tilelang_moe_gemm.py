"""TileLang MXFP4 MoE GEMM（单专家组）：反量化用 LUT + fp16 MMA。

对应 sglang prefill 的 fused_moe_kernel_gptq_awq（实测只有 975 GFLOPS）。
"""
import time

import torch
import tilelang
import tilelang.language as T


def build(P, N, K, bm, bn, bk, threads=128, stages=2):
    @tilelang.jit
    def _k(P, N, K, bm, bn, bk):
        @T.prim_func
        def main(
            A: T.Tensor((P, K), "float16"),
            W: T.Tensor((N, K // 2), "uint8"),
            S: T.Tensor((N, K // 32), "uint8"),
            L4: T.Tensor((16,), "float32"),
            L8: T.Tensor((256,), "float32"),
            C: T.Tensor((P, N), "float32"),
        ):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(P, bm), threads=threads) as (bx, by):
                As = T.alloc_shared((bm, bk), "float16")
                Bs = T.alloc_shared((bk, bn), "float16")
                Wt = T.alloc_shared((bn, bk // 2), "uint8")
                St = T.alloc_shared((bn, bk // 32), "uint8")
                Cl = T.alloc_fragment((bm, bn), "float")
                T.clear(Cl)
                for k0 in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                    T.copy(A[by * bm, k0 * bk], As)
                    T.copy(W[bx * bn, k0 * bk // 2], Wt)
                    T.copy(S[bx * bn, k0 * bk // 32], St)
                    for kk, nn in T.Parallel(bk, bn):
                        byte = Wt[nn, kk // 2]
                        nib = (byte >> (4 * (kk % 2))) & 15
                        Bs[kk, nn] = (
                            L4[nib] * L8[St[nn, kk // 32]]
                        ).astype("float16")
                    T.gemm(As, Bs, Cl)
                T.copy(Cl, C[by * bm, bx * bn])

        return main

    return _k(P, N, K, bm, bn, bk)


def main():
    dev = "musa"
    # 真实 prefill 规模：134870 pairs / 512 experts ≈ 263 tok/expert
    P, N, K = 256, 640, 2560
    W = torch.randint(0, 256, (N, K // 2), device=dev, dtype=torch.uint8)
    S = torch.full((N, K // 32), 127, device=dev, dtype=torch.uint8)
    A = (torch.randn(P, K, device=dev) * 0.1).to(torch.float16)
    C = torch.zeros(P, N, device=dev, dtype=torch.float32)

    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=dev)
    L4 = e2m1.float()
    L8 = torch.exp2(torch.arange(256, device=dev, dtype=torch.float32) - 127)

    for bm, bn, bk in [(64, 64, 64), (64, 128, 64), (128, 128, 64), (64, 64, 128)]:
        try:
            kern = build(P, N, K, bm, bn, bk)
            kern(A, W, S, L4, L8, C)
            torch.musa.synchronize()
        except Exception as ex:
            print(f"  {bm}x{bn}x{bk}: BUILD/RUN FAIL {type(ex).__name__}: {str(ex)[:70]}", flush=True)
            continue
        # 参考：numpy 级反量化
        ref = torch.zeros(P, N, device=dev, dtype=torch.float32)
        lo = L4[(W & 0xF).long()]
        hi = L4[((W >> 4) & 0xF).long()]
        wd = torch.stack((lo, hi), -1).reshape(N, K) * L8[S.long()].repeat_interleave(32, dim=1)
        ref = A.float() @ wd.T
        rel = float((C - ref).abs().max() / ref.abs().max())
        for _ in range(2):
            kern(A, W, S, L4, L8, C)
        torch.musa.synchronize()
        t0 = time.perf_counter()
        R = 20
        for _ in range(R):
            kern(A, W, S, L4, L8, C)
        torch.musa.synchronize()
        ms = (time.perf_counter() - t0) / R * 1e3
        tf = 2 * P * N * K / ms / 1e9
        print(f"  {bm}x{bn}x{bk}: {ms:7.3f} ms  {tf:7.1f} TFLOPS  rel_err={rel:.2e}", flush=True)


main()
