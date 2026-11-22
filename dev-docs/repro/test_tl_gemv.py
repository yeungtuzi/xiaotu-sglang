#!/usr/bin/env python3
"""TileLang M=1 GEMV：测 shared-expert 形状的达成带宽（bf16 vs fp8 权重）。"""
import torch
import tilelang
from tilelang import language as T

torch.musa.set_device(0)


def build(N, K, block_n, block_k, dtype, threads=128, num_stages=3):
    acc_t = T.float32

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _kern():
        @T.prim_func
        def kernel(
            W: T.Tensor([N, K], dtype),          # type: ignore
            X: T.Tensor([K], dtype),             # type: ignore
            Y: T.Tensor([N], acc_t),             # type: ignore
        ):
            with T.Kernel(T.ceildiv(N, block_n), threads=threads) as bn:
                w_s = T.alloc_shared([block_n, block_k], dtype)
                x_s = T.alloc_shared([block_k], dtype)
                prod = T.alloc_fragment([block_n, block_k], acc_t)
                acc = T.alloc_fragment([block_n], acc_t)
                T.clear(acc)
                for ko in T.Pipelined(T.ceildiv(K, block_k), num_stages=num_stages):
                    T.copy(W[bn * block_n, ko * block_k], w_s)
                    T.copy(X[ko * block_k], x_s)
                    for i, j in T.Parallel(block_n, block_k):
                        prod[i, j] = w_s[i, j] * x_s[j]
                    T.reduce_sum(prod, acc, dim=1, clear=False)
                for i in T.Parallel(block_n):
                    Y[bn * block_n + i] = acc[i]

        return kernel

    return _kern()


def bench(fn, n=50):
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / n * 1000


shapes = [(1280, 2560, "gate_up"), (2560, 640, "down")]
for N, K, name in shapes:
    for dtype, tdt in ((T.bfloat16, torch.bfloat16), (T.float8_e4m3fn, torch.float8_e4m3fn)):
        W = torch.randn(N, K, dtype=torch.float32).to(tdt).to("musa")
        x = torch.randn(K, dtype=torch.float32).to(tdt).to("musa")
        y = torch.zeros(N, dtype=torch.float32, device="musa")
        nbytes = N * K * (2 if tdt is torch.bfloat16 else 1)
        best = None
        for bnk in (64, 128):
            for bkk in (128, 256):
                if bkk > K:
                    continue
                try:
                    k = build(N, K, bnk, bkk, dtype)
                    k(W, x, y)
                    torch.musa.synchronize()
                    t = bench(lambda: k(W, x, y))
                    gbs = nbytes / (t * 1e-6) / 1e9
                    if best is None or t < best[0]:
                        best = (t, gbs, bnk, bkk)
                except Exception as e:
                    print(f"  {name} bn={bnk} bk={bkk} {str(e)[:80]}")
        if best:
            print(f"{name} [{N}x{K}] {str(tdt).split('.')[-1]:16s} "
                  f"best {best[0]:7.1f} µs -> {best[1]:7.1f} GB/s (bn={best[2]}, bk={best[3]})")
