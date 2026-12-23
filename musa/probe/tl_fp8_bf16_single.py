#!/usr/bin/env python3
"""Bounded-time check of the fp8-storage / bf16-compute GEMV.

Two fixes over the previous attempt:
  * weights/activations are moved to the device **outside** the timed lambda
    (the earlier numbers timed an 84 MB H2D per iteration, not the kernel), and
  * every timing loop has a wall-clock budget (default 1.5 s) instead of a fixed
    iteration count, so a slow or hung config cannot stall the run.

It also isolates one 32-wide K block first: if a single block is wrong there is
no point timing the full K loop.

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/tl_fp8_bf16_single.py
"""

import sys
import time

import torch
import tilelang
import tilelang.language as T

M_PAD = 16
KB = 32
BN, THREADS = 128, 128
BUDGET_S = 1.5


def build(n: int, k: int, bn: int = BN):
    nkb = k // KB

    @tilelang.jit(out_idx=[-1])
    def factory():
        @T.prim_func
        def main(
            X: T.Tensor((M_PAD, k), "bfloat16"),
            W: T.Tensor((n, k), "float8_e4m3"),
            S: T.Tensor((n // 32, nkb), "float32"),
            Out: T.Tensor((M_PAD, n), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(n, bn), threads=THREADS) as bx:
                acc = T.alloc_fragment((M_PAD, bn), "float32")
                x_s = T.alloc_shared((M_PAD, KB), "bfloat16")
                w_q = T.alloc_shared((bn, KB), "float8_e4m3")
                w_d = T.alloc_shared((bn, KB), "bfloat16")
                s_s = T.alloc_shared((bn // 32,), "float32")
                T.clear(acc)
                for kb in T.Pipelined(nkb, num_stages=2):
                    T.copy(X[0, kb * KB], x_s)
                    T.copy(W[bx * bn, kb * KB], w_q)
                    for _j in T.Parallel(bn // 32):
                        s_s[_j] = S[bx * bn // 32 + _j, kb]
                    for i, j in T.Parallel(bn, KB):
                        w_d[i, j] = (w_q[i, j].astype("float32") * s_s[i // 32]).astype("bfloat16")
                    T.gemm(x_s, w_d, acc, transpose_B=True)
                for i, j in T.Parallel(M_PAD, bn):
                    Out[i, bx * bn + j] = acc[i, j].astype("bfloat16")

        return main

    return factory()


def budget_time(fn, budget_s: float = BUDGET_S) -> float:
    """Median-free timing with a hard wall-clock budget."""
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    n = 0
    while True:
        fn()
        n += 1
        if n % 10 == 0 and time.perf_counter() - t0 > budget_s:
            break
        if n > 2000:
            break
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / n * 1e6


def make(n: int, k: int, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn(n, k, generator=g) * 0.02
    wq = w.to(torch.float8_e4m3fn)
    scale = (w.view(n // 32, 32, k // 32, 32).abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-8)
    wb = (wq.float().view(n // 32, 32, k // 32, 32) * scale[:, None, :, None]).reshape(n, k).bfloat16()
    x = (torch.randn(M_PAD, k, generator=g) * 0.1).bfloat16()
    return wq, scale.float(), wb, x


def main() -> int:
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    ok_all = True

    # step 1: a single 32-wide K block - is the formulation right at all?
    wq, sc, wb, x = make(256, KB)
    kern = build(256, KB)
    a = (x.to(dev), wq.to(dev), sc.to(dev))
    out = kern(*a).float().cpu()
    ref = (x.float() @ wb.float().t())
    rel = (out - ref).abs().max().item() / ref.abs().max().item()
    print(f"single block (256x32): rel_err={rel:.3e} {'OK' if rel <= 5e-2 else 'FAIL'}")
    ok_all &= rel <= 5e-2

    if not ok_all:
        print("single block already wrong -> fix the formulation before timing")
        return 1

    # step 2: full K, timed with a budget and with tensors hoisted to the device
    for name, n, k in [("wq_b", 32768, 1280), ("ex_w2", 5120, 2304)]:
        wq, sc, wb, x = make(n, k)
        kern = build(n, k)
        dq, dsc, dwb, dx = wq.to(dev), sc.to(dev), wb.to(dev), x.to(dev)
        out = kern(dx, dq, dsc).float().cpu()
        ref = (x.float() @ wb.float().t())
        rel = (out - ref).abs().max().item() / ref.abs().max().item()
        bf16_us = budget_time(lambda: torch.mm(dx, dwb.t()))
        us = budget_time(lambda: kern(dx, dq, dsc))
        gbs = n * k / us / 1e3
        passed = rel <= 5e-2 and gbs <= 1500.0
        ok_all &= passed
        print(f"{name:<6} {n}x{k}: rel_err={rel:.2e} fp8_us={us:7.1f} ({gbs:4.0f} GB/s) "
              f"bf16_us={bf16_us:7.1f} speedup={bf16_us / us:4.2f}x "
              f"{'OK' if passed else 'FAIL'}")

    print("ALL PASS" if ok_all else "1 FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
