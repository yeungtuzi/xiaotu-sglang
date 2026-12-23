"""两段式：MXFP4 -> fp16 反量化（带宽受限）+ 纯 fp16 GEMM（TileLang）。"""
import time

import torch
import triton
import triton.language as tl
import tilelang
import tilelang.language as T


@triton.jit
def _deq(W, S, OUT, N: tl.constexpr, K: tl.constexpr, BK: tl.constexpr):
    """W[N, K/2] uint8 + S[N, K/32] -> OUT[N, K] fp16"""
    n = tl.program_id(0)
    kb = tl.program_id(1)
    cols = kb * BK + tl.arange(0, BK)
    b = tl.load(W + n * (K // 2) + (cols // 2)).to(tl.int32)
    nib = tl.where(cols % 2 == 0, b & 0xF, (b >> 4) & 0xF)
    m = nib & 7
    sgn = (nib >> 3) & 1
    bits = ((14 + (m >> 1)) << 10) | ((m & 1) << 9)
    v = tl.where(m >= 2, bits, tl.where(m == 1, 0x3800, 0)) | (sgn << 15)
    f = v.to(tl.uint16).to(tl.float16, bitcast=True)
    sc = tl.load(S + n * (K // 32) + cols // 32).to(tl.int32)
    f = (f.to(tl.uint16, bitcast=True).to(tl.int32) + ((sc - 127) << 10)).to(tl.uint16)
    tl.store(OUT + n * K + cols, f.to(tl.float16, bitcast=True))


def gemm_fp16(M, N, K, bm=128, bn=128, bk=64):
    @tilelang.jit
    def _k(M, N, K, bm, bn, bk):
        @T.prim_func
        def main(A: T.Tensor((M, K), "float16"), B: T.Tensor((K, N), "float16"),
                 C: T.Tensor((M, N), "float32")):
            with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=128) as (bx, by):
                As = T.alloc_shared((bm, bk), "float16")
                Bs = T.alloc_shared((bk, bn), "float16")
                Cl = T.alloc_fragment((bm, bn), "float")
                T.clear(Cl)
                for k in T.Pipelined(T.ceildiv(K, bk), num_stages=2):
                    T.copy(A[by * bm, k * bk], As)
                    T.copy(B[k * bk, bx * bn], Bs)
                    T.gemm(As, Bs, Cl)
                T.copy(Cl, C[by * bm, bx * bn])

        return main

    return _k(M, N, K, bm, bn, bk)


dev = "musa"
# 单层 MoE 全量专家：N = 640 (gate+up), K = 2560
N, K = 640, 2560
W = torch.randint(0, 256, (N, K // 2), device=dev, dtype=torch.uint8)
S = torch.full((N, K // 32), 127, device=dev, dtype=torch.uint8)
OUT = torch.zeros(N, K, device=dev, dtype=torch.float16)

grid = (N, triton.cdiv(K, 1024))
_deq[grid](W, S, OUT, N, K, 1024)
torch.musa.synchronize()
# 校验
e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=dev)
lo = e2m1[(W & 0xF).long()]
hi = e2m1[((W >> 4) & 0xF).long()]
ref = torch.stack((lo, hi), -1).reshape(N, K)
err = float((OUT.float() - ref).abs().max())
print(f"[dequant] max_err={err:.4e}", flush=True)

for _ in range(3):
    _deq[grid](W, S, OUT, N, K, 1024)
torch.musa.synchronize()
t0 = time.perf_counter()
R = 30
for _ in range(R):
    _deq[grid](W, S, OUT, N, K, 1024)
torch.musa.synchronize()
ms = (time.perf_counter() - t0) / R * 1e3
gb = (N * K // 2 + N * K // 32 + N * K * 2) / 1e9
print(f"[dequant] {ms:.3f} ms  ({gb/ms*1e3:.0f} GB/s, {gb*1e3:.1f} MB)", flush=True)

# GEMM：单层 MoE 全部 pair（134870 行按专家分组，这里用 M=8192 片段代表）
for M in (2048, 8192):
    B = OUT.T.contiguous()
    A = (torch.randn(M, K, device=dev) * 0.1).to(torch.float16)
    C = torch.zeros(M, N, device=dev, dtype=torch.float32)
    kern = gemm_fp16(M, N, K)
    kern(A, B, C)
    torch.musa.synchronize()
    for _ in range(2):
        kern(A, B, C)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    R = 20
    for _ in range(R):
        kern(A, B, C)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / R * 1e3
    print(f"[gemm] M={M} {ms:.3f} ms  {2*M*N*K/ms/1e9:.1f} TFLOPS", flush=True)
