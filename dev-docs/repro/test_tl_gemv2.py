#!/usr/bin/env python3
"""TileLang M=1 GEMV v2：split-K + 向量化，目标把 1.6 MB 的 down_proj 从 ~21.6 µs 压到 ~5 µs。"""
import torch
import tilelang
from tilelang import language as T

torch.musa.set_device(0)
PASS = {
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
}


def build(N, K, bn, bk, sk, dtype, threads, stages=2):
    @tilelang.jit(pass_configs=PASS)
    def _k():
        @T.prim_func
        def kernel(
            W: T.Tensor([N, K], dtype),      # type: ignore
            X: T.Tensor([K], dtype),         # type: ignore
            Y: T.Tensor([N], T.float32),     # type: ignore
        ):
            with T.Kernel(T.ceildiv(N, bn), sk, threads=threads) as (b_n, b_k):
                w_s = T.alloc_shared([bn, bk], dtype)
                x_s = T.alloc_shared([bk], dtype)
                prod = T.alloc_fragment([bn, bk], T.float32)
                acc = T.alloc_fragment([bn], T.float32)
                T.clear(acc)
                k_per = T.ceildiv(T.ceildiv(K, bk), sk)
                for ko in T.Pipelined(k_per, num_stages=stages):
                    kk = (b_k * k_per + ko) * bk
                    T.copy(W[b_n * bn, kk], w_s)
                    T.copy(X[kk], x_s)
                    for i, j in T.Parallel(bn, bk):
                        prod[i, j] = w_s[i, j] * x_s[j]
                    T.reduce_sum(prod, acc, dim=1, clear=False)
                for i in T.Parallel(bn):
                    T.atomic_add(Y[b_n * bn + i], acc[i])

        return kernel

    return _k()


def bench(fn, n=100):
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / n * 1000


for N, K in ((2560, 640), (1280, 2560)):
    for tdt, tl_t, nb in ((torch.bfloat16, T.bfloat16, 2), (torch.float8_e4m3fn, T.float8_e4m3fn, 1)):
        W = torch.randn(N, K, dtype=torch.float32).to(tdt).to("musa")
        x = torch.randn(K, dtype=torch.float32).to(tdt).to("musa")
        y = torch.zeros(N, dtype=torch.float32, device="musa")
        nbytes = N * K * nb
        rows = []
        for bn in (128, 256):
            for bk in (256,):
                if bk > K:
                    continue
                for sk in (4, 8, 16, 32):
                    for th in (256,):
                        try:
                            kern = build(N, K, bn, bk, sk, tl_t, th)
                            y.zero_()
                            kern(W, x, y)
                            torch.musa.synchronize()
                            t = bench(lambda: kern(W, x, y))
                            rows.append((t, nbytes / (t * 1e-6) / 1e9, bn, bk, sk, th))
                        except Exception:
                            pass
        rows.sort()
        for r in rows[:3]:
            print(f"[{N}x{K}] {'bf16' if nb==2 else 'fp8 '} {r[0]:6.1f} µs "
                  f"{r[1]:7.1f} GB/s  bn={r[2]} bk={r[3]} sk={r[4]} th={r[5]}")
