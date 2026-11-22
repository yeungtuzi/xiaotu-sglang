#!/usr/bin/env python3
"""Triton M=1 GEMV，图内计时（capture 50 次），对标厂商 17.6 us/kernel。"""
import torch
import triton
import triton.language as tl

torch.musa.set_device(0)


@triton.jit
def _gemv(W, X, Y, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(W + offs_n[:, None] * K + offs_k[None, :])
        x = tl.load(X + offs_k).to(tl.float32)
        acc += tl.sum(w.to(tl.float32) * x[None, :], axis=1)
    tl.store(Y + offs_n, acc.to(Y.dtype.element_ty))


def launch(W, X, Y, bn, bk, nw):
    N, K = W.shape
    _gemv[(triton.cdiv(N, bn),)](W, X, Y, K, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw,
                                 num_stages=2)


def time_graph(fn, rep=50, reps=10):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        for _ in range(rep):
            fn()
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(reps):
        g.replay()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / (reps * rep) * 1000


for N, K in ((1280, 2560), (2560, 640)):
    W = torch.randn(N, K, dtype=torch.bfloat16, device="musa")
    X = torch.randn(K, dtype=torch.bfloat16, device="musa")
    Y = torch.zeros(N, dtype=torch.float32, device="musa")
    ref = (W.float() @ X.float())
    best = None
    for bn in (8, 16, 32):
        for bk in (256, 512, 1024):
            if bk > K:
                continue
            for nw in (2, 4):
                try:
                    launch(W, X, Y, bn, bk, nw)
                    torch.musa.synchronize()
                    err = (Y - ref).abs().max().item()
                    t = time_graph(lambda: launch(W, X, Y, bn, bk, nw))
                    if best is None or t < best[0]:
                        best = (t, bn, bk, nw, err)
                except Exception as e:
                    print(f"  skip bn={bn} bk={bk} nw={nw}: {str(e)[:60]}")
    if best:
        gb = N * K * 2 / 1e9
        print(f"[{N}x{K}] best {best[0]:6.2f} µs -> {gb/(best[0]*1e-6):6.1f} GB/s "
              f"(bn={best[1]} bk={best[2]} nw={best[3]}, max|err|={best[4]:.4f})")


@triton.jit
def _gemv_row(W, X, Y, K, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    w = tl.load(W + pid * K + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    acc = tl.sum(w * x, axis=0)
    tl.store(Y + pid, acc.to(Y.dtype.element_ty))


def launch_row(W, X, Y, nw):
    N, K = W.shape
    _gemv_row[(N,)](W, X, Y, K, BLOCK_K=triton.next_power_of_2(K), num_warps=nw,
                    num_stages=1)


print("--- 每行一个 program 的版本 ---")
for N, K in ((1280, 2560), (2560, 640)):
    W = torch.randn(N, K, dtype=torch.bfloat16, device="musa")
    X = torch.randn(K, dtype=torch.bfloat16, device="musa")
    Y = torch.zeros(N, dtype=torch.float32, device="musa")
    ref = W.float() @ X.float()
    best = None
    for nw in (1, 2, 4, 8):
        try:
            launch_row(W, X, Y, nw)
            torch.musa.synchronize()
            err = (Y - ref).abs().max().item()
            t = time_graph(lambda: launch_row(W, X, Y, nw))
            if best is None or t < best[0]:
                best = (t, nw, err)
        except Exception as e:
            print(f"  skip nw={nw}: {str(e)[:60]}")
    if best:
        gb = N * K * 2 / 1e9
        print(f"[{N}x{K}] row-per-prog best {best[0]:6.2f} µs -> {gb/(best[0]*1e-6):6.1f} GB/s "
              f"(nw={best[1]}, err={best[2]:.4f})")
