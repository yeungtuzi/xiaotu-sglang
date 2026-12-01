#!/usr/bin/env python3
"""Sweep TileLang FP8 GEMV tile shapes to find the real optimum.

The user's point (2026-12-01): registers are 128 per thread, so dropping BK from
256 straight to 64 may have over-shallowed the pipeline. The accumulator is
``BN * BK`` floats spread over ``threads`` lanes:

  BN=64  BK=64  threads=128 -> 32 regs/thread (1/4 of budget)
  BN=64  BK=128 threads=128 -> 64 regs/thread (1/2)
  BN=64  BK=192 threads=128 -> 96 regs/thread (3/4)
  BN=128 BK=128 threads=256 -> 64 regs/thread

So sweep BK/BN/threads instead of assuming BK=64 is optimal.

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/tl_fp8_sweep.py
"""

import time

import torch
import tilelang
import tilelang.language as T

HBM_GBS = 1500.0
SHAPES = [("wq_b", 32768, 1280), ("ex_w1", 2304, 5120)]
CONFIGS = [
    (64, 64, 128, 3),
    (64, 128, 128, 3),
    (64, 192, 128, 3),
    (64, 256, 128, 3),
    (128, 64, 128, 3),
    (128, 128, 128, 3),
    (128, 128, 256, 3),
    (64, 128, 256, 3),
    (64, 128, 128, 4),
    (128, 256, 256, 2),
]


def build(n, k, BN, BK, threads, stages):
    NS = BK // 32

    @tilelang.jit(out_idx=[-1])
    def make():
        @T.prim_func
        def main(
            X: T.Tensor((1, k), "bfloat16"),
            W: T.Tensor((n, k), "float8_e4m3"),
            S: T.Tensor((n // 32, k // 32), "float32"),
            Out: T.Tensor((1, n), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(n, BN), threads=threads) as bx:
                acc = T.alloc_fragment((BN, BK), "float32")
                red = T.alloc_fragment((BN,), "float32")
                w_s = T.alloc_shared((BN, BK), "float8_e4m3")
                s_s = T.alloc_shared((BN // 32, NS), "float32")
                x_s = T.alloc_shared((BK,), "bfloat16")
                T.clear(acc)
                for ko in T.Pipelined(k // BK, num_stages=stages):
                    T.copy(W[bx * BN, ko * BK], w_s)
                    T.copy(S[bx * BN // 32, ko * NS], s_s)
                    T.copy(X[0, ko * BK], x_s)
                    for i, j in T.Parallel(BN, BK):
                        acc[i, j] += (
                            w_s[i, j].astype("float32")
                            * s_s[i // 32, j // 32]
                            * x_s[j].astype("float32")
                        )
                T.reduce_sum(acc, red, dim=1)
                T.copy(red, Out[0, bx * BN])

        return main

    return make()


def time_wall(fn, iters=50):
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def make_weights(n, k, dev, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.02).to(torch.float8_e4m3fn)
    s = torch.rand(n // 32, k // 32, generator=g) + 0.5
    return w.to(dev), s.to(dev)


def main() -> int:
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    print(f"tilelang {tilelang.__version__}, ceiling {HBM_GBS:.0f} GB/s")
    print(f"{'shape':<7}{'BN':>4}{'BK':>5}{'thr':>5}{'stg':>4}{'regs/thr':>9}"
          f"{'us':>9}{'GB/s':>8}")
    best = {}
    for name, n, k in SHAPES:
        w, s = make_weights(n, k, dev)
        x = torch.randn(1, k, device=dev, dtype=torch.bfloat16) * 0.1
        for BN, BK, threads, stages in CONFIGS:
            if BK > k:
                continue
            try:
                kern = build(n, k, BN, BK, threads, stages)
                kern(x, w, s)  # compile + run once
                us = time_wall(lambda: kern(x, w, s))
            except Exception as exc:  # noqa: BLE001 - report and continue the sweep
                print(f"{name:<7}{BN:>4}{BK:>5}{threads:>5}{stages:>4}   ERR {type(exc).__name__}: {str(exc)[:48]}")
                continue
            gbs = n * k / us / 1e3
            regs = BN * BK / threads
            if gbs > best.get(name, (0,))[0]:
                best[name] = (gbs, BN, BK, threads, stages, us)
            flag = "" if gbs <= HBM_GBS * 1.05 else "  <- OVER CEILING"
            print(f"{name:<7}{BN:>4}{BK:>5}{threads:>5}{stages:>4}{regs:>9.0f}"
                  f"{us:>9.1f}{gbs:>8.0f}{flag}")
    print()
    for name, (gbs, BN, BK, threads, stages, us) in best.items():
        step = us * 40 / 1000
        print(f"best {name:<6} BN={BN} BK={BK} threads={threads} stages={stages}"
              f" -> {gbs:.0f} GB/s, {us:.1f} us/layer-proxy, {step:.1f} ms x40")
    ok = all(v[0] <= HBM_GBS * 1.05 for v in best.values())
    print("ALL PASS" if ok else "1 FAILED (implausible bandwidth)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
