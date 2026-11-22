#!/usr/bin/env python3
"""TileLang 版 w8a8 block-fp8 M=1 GEMV（大 tile + 张量核 / 双缓冲），对标厂商 musa_asm 574 GB/s。"""
import torch
import tilelang
import tilelang.language as T

N, K = 5120, 2560
BLOCK_M = 16
BLOCK_N = 128
BLOCK_K = 128      # = fp8 block scale 粒度
STAGES = 3
THREADS = 128


@tilelang.jit(out_idx=None)
def tl_gemv(block_m=BLOCK_M, block_n=BLOCK_N, block_k=BLOCK_K, stages=STAGES,
            threads=THREADS):
    nblk = K // block_k

    @T.prim_func
    def kernel(
        X: T.Tensor([block_m, K], "float8_e4m3fn"),        # type: ignore
        XS: T.Tensor([nblk], "float32"),                   # type: ignore
        W: T.Tensor([N, K], "float8_e4m3fn"),              # type: ignore
        WS: T.Tensor([N // block_k, nblk], "float32"),     # type: ignore
        OUT: T.Tensor([block_m, N], "bfloat16"),           # type: ignore
    ):
        with T.Kernel(N // block_n, threads=threads) as bn:
            w_s = T.alloc_shared([block_n, block_k], "float8_e4m3fn")
            x_s = T.alloc_shared([block_m, block_k], "float8_e4m3fn")
            acc = T.alloc_fragment([block_n, block_m], "float32")
            tot = T.alloc_fragment([block_n, block_m], "float32")
            T.clear(tot)
            for ko in T.Pipelined(nblk, num_stages=stages):
                T.copy(W[bn * block_n, ko * block_k], w_s)
                T.copy(X[0, ko * block_k], x_s)
                T.gemm(w_s, x_s, acc, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(block_n, block_m):
                    tot[i, j] += acc[i, j] * (WS[bn, ko] * XS[ko])
            for i in T.Parallel(block_n):
                OUT[0, bn * block_n + i] = T.cast(tot[i, 0], "bfloat16")

    return kernel


torch.musa.set_device(0)
dev = "musa"
torch.manual_seed(0)
w = (torch.randn(N, K, device=dev) * 0.02).to(torch.float8_e4m3fn)
x = torch.randn(1, K, device=dev) * 2
# per-128-group 量化
nblk = K // BLOCK_K
xg = x.view(nblk, BLOCK_K)
xs = (xg.abs().amax(dim=1) / 448.0).clamp(min=1e-8).to(torch.float32)
xf = (xg / xs[:, None]).to(torch.float8_e4m3fn)
xp = torch.zeros(BLOCK_M, K, dtype=torch.float8_e4m3fn, device=dev)
xp[0] = xf.view(K)
ws = torch.rand(N // BLOCK_K, nblk, dtype=torch.float32, device=dev) * 0.01
out = torch.zeros(BLOCK_M, N, dtype=torch.bfloat16, device=dev)

kern = tl_gemv()
kern(xp, xs, w, ws, out)
torch.musa.synchronize()

# 参考：反量化后 matmul
wd = w.float().view(N // BLOCK_K, BLOCK_K, nblk, BLOCK_K)
wdf = (wd * ws[:, None, :, None]).reshape(N, K)
xd = (xf.float() * xs.repeat_interleave(BLOCK_K).unsqueeze(0))
ref = (xd @ wdf.T)[0]
d = (out[0].float() - ref).abs()
print(f"out max|diff|={d.max().item():.5f} rel={(d.max()/ref.abs().max().clamp(min=1e-6)).item():.3e}")

for _ in range(5):
    kern(xp, xs, w, ws, out)
torch.musa.synchronize()
e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
e0.record()
for _ in range(200):
    kern(xp, xs, w, ws, out)
e1.record()
torch.musa.synchronize()
us = e0.elapsed_time(e1) / 200 * 1000
nb = N * K
print(f"TileLang fp8 gemv [{N}x{K}]: {us:.1f} µs -> {nb/(us*1e-6)/1e9:.1f} GB/s")
