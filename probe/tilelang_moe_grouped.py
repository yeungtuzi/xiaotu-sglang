"""TileLang 分组 GEMM：MXFP4 权重 + 内核内反量化（n-major 共享布局）+ fp16 MMA。

对应 prefill 的 fused_moe_kernel_gptq_awq（实测 975 GFLOPS）。
"""
import time

import torch
import tilelang
import tilelang.language as T


def build(P, E, N, K, bm, bn, bk, threads=128, stages=2):
    @tilelang.jit
    def _k(P, E, N, K, bm, bn, bk):
        @T.prim_func
        def main(
            A: T.Tensor((P, K), "float16"),
            W: T.Tensor((E, N, K // 2), "uint8"),
            S: T.Tensor((E, N, K // 32), "uint8"),
            L4: T.Tensor((16,), "float32"),
            L8: T.Tensor((256,), "float32"),
            EXP: T.Tensor((T.ceildiv(P, bm),), "int32"),
            C: T.Tensor((P, N), "float32"),
        ):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(P, bm), threads=threads) as (bx, by):
                As = T.alloc_shared((bm, bk), "float16")
                Bd = T.alloc_shared((bn, bk), "float16")
                Wt = T.alloc_shared((bn, bk // 2), "uint8")
                Cl = T.alloc_fragment((bm, bn), "float")
                e = EXP[by]
                T.clear(Cl)
                for k0 in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                    T.copy(A[by * bm, k0 * bk], As)
                    T.copy(W[e, bx * bn, k0 * (bk // 2)], Wt)
                    for nn, kk in T.Parallel(bn, bk):
                        byte = Wt[nn, kk // 2]
                        nib = (byte >> (4 * (kk % 2))) & 15
                        sc = S[e, bx * bn + nn, k0 * (bk // 32) + kk // 32]
                        Bd[nn, kk] = (L4[nib] * L8[sc]).astype("float16")
                    T.gemm(As, Bd, Cl, transpose_B=True)
                T.copy(Cl, C[by * bm, bx * bn])

        return main

    return _k(P, E, N, K, bm, bn, bk)


def main():
    dev = "musa"
    E, N, K = 8, 640, 2560
    P = 1024
    W = torch.randint(0, 256, (E, N, K // 2), device=dev, dtype=torch.uint8)
    S = torch.full((E, N, K // 32), 127, device=dev, dtype=torch.uint8)
    A = (torch.randn(P, K, device=dev) * 0.1).to(torch.float16)
    C = torch.zeros(P, N, device=dev, dtype=torch.float32)
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=dev)
    L4 = e2m1.float()
    L8 = torch.exp2(torch.arange(256, device=dev, dtype=torch.float32) - 127)

    for bm, bn, bk in [(64, 64, 64), (64, 128, 64), (128, 128, 64)]:
        exp_host = torch.arange(P // bm, device=dev, dtype=torch.int32) % E
        try:
            kern = build(P, E, N, K, bm, bn, bk)
            kern(A, W, S, L4, L8, exp_host, C)
            torch.musa.synchronize()
        except Exception as ex:
            print(f"  {bm}x{bn}x{bk}: FAIL {type(ex).__name__}: {str(ex)[:80]}", flush=True)
            continue
        # 参考
        lo = L4[(W & 0xF).long()]
        hi = L4[((W >> 4) & 0xF).long()]
        wd = torch.stack((lo, hi), -1).reshape(E, N, K) * L8[S.long()].repeat_interleave(32, dim=2)
        ref = torch.zeros(P, N, device=dev, dtype=torch.float32)
        for i in range(P):
            e = int(exp_host[i // bm])
            ref[i] = A[i].float() @ wd[e].float().T
        rel = float((C - ref).abs().max() / ref.abs().max())
        for _ in range(2):
            kern(A, W, S, L4, L8, exp_host, C)
        torch.musa.synchronize()
        t0 = time.perf_counter()
        R = 20
        for _ in range(R):
            kern(A, W, S, L4, L8, exp_host, C)
        torch.musa.synchronize()
        ms = (time.perf_counter() - t0) / R * 1e3
        print(f"  {bm}x{bn}x{bk}: {ms:7.3f} ms  {2*P*N*K/ms/1e9:7.1f} TFLOPS  rel_err={rel:.2e}", flush=True)


main()
