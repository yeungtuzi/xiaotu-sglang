#!/usr/bin/env python3
"""TileLang M=1 GEMV v3：**用 CUDA graph 包 50 次**再计时。

v1/v2 的计时被 Python 发射开销污染（GPU 工作 ~2 µs，CPU 入队 ~20 µs ⇒ 测到的是发射开销）。
"""
import torch
import tilelang
from tilelang import language as T

torch.musa.set_device(0)
PASS = {
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
}
REP = 50


def build(N, K, bn, bk, dtype, threads, stages=3):
    @tilelang.jit(pass_configs=PASS)
    def _k():
        @T.prim_func
        def kernel(
            W: T.Tensor([N, K], dtype),      # type: ignore
            X: T.Tensor([K], dtype),         # type: ignore
            Y: T.Tensor([N], T.float32),     # type: ignore
        ):
            with T.Kernel(T.ceildiv(N, bn), threads=threads) as b_n:
                w_s = T.alloc_shared([bn, bk], dtype)
                x_s = T.alloc_shared([bk], dtype)
                prod = T.alloc_fragment([bn, bk], T.float32)
                acc = T.alloc_fragment([bn], T.float32)
                T.clear(acc)
                for ko in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                    T.copy(W[b_n * bn, ko * bk], w_s)
                    T.copy(X[ko * bk], x_s)
                    for i, j in T.Parallel(bn, bk):
                        prod[i, j] = w_s[i, j] * x_s[j]
                    T.reduce_sum(prod, acc, dim=1, clear=False)
                for i in T.Parallel(bn):
                    Y[b_n * bn + i] = acc[i]

        return kernel

    return _k()


def time_graph(fn, rep=REP):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    g = torch.musa.CUDAGraph()
    with torch.musa.graph(g):
        for _ in range(rep):
            fn()
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(5):
        g.replay()
    e1.record()
    torch.musa.synchronize()
    per = e0.elapsed_time(e1) / (5 * rep)
    # 空图基线（graph replay 固定开销）
    return per * 1000


for N, K in ((2560, 640), (1280, 2560)):
    for tdt, tl_t, nb in ((torch.bfloat16, T.bfloat16, 2), (torch.float8_e4m3fn, T.float8_e4m3fn, 1)):
        W = torch.randn(N, K, dtype=torch.float32).to(tdt).to("musa")
        x = torch.randn(K, dtype=torch.float32).to(tdt).to("musa")
        y = torch.zeros(N, dtype=torch.float32, device="musa")
        nbytes = N * K * nb
        rows = []
        for bn in (64, 128, 256):
            for bk in (128, 256):
                if bk > K:
                    continue
                for th in (128, 256):
                    try:
                        kern = build(N, K, bn, bk, tl_t, th)
                        kern(W, x, y)
                        torch.musa.synchronize()
                        t = time_graph(lambda: kern(W, x, y))
                        rows.append((t, nbytes / (t * 1e-6) / 1e9, bn, bk, th))
                    except Exception as e:
                        pass
        rows.sort()
        for r in rows[:3]:
            print(f"[{N}x{K}] {'bf16' if nb==2 else 'fp8 '} {r[0]:6.2f} µs "
                  f"{r[1]:7.1f} GB/s  bn={r[2]} bk={r[3]} th={r[4]}")
