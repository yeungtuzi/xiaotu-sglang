#!/usr/bin/env python3
"""TileLang FP8 (e4m3) block-32 decode GEMV — target: match the bf16 path.

Context: our existing Triton fp8 GEMV reaches only 44-860 GB/s (bf16 torch.mm
does 1.3-1.5 TB/s), so FP8 storage was a loss on decode. The user asked for a
TileLang implementation that reaches bf16-like bandwidth; decode with FP8 weights
halves the bytes, which is the only lever left once the kernel hits peak HBM.

Kernel shape: out[1, N] = x[1, K] @ (W[N, K] * scale[N, K/32]).T
  * weights stay FP8 in HBM (1 B/elem),
  * dequantisation to fp32 happens in registers, one scale per 32-wide group,
  * accumulation is fp32, output bf16.

Bench columns: Triton v2 (old production prototype), bf16 torch.mm, TileLang FP8
— all on the same shapes so the FP8 saving can be judged against the real bar.

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/tl_fp8_gemv.py
"""

import pathlib
import sys
import time

import torch
import triton

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from fp8_gemv_v2 import _gemv_v2_kernel, make_weights  # noqa: E402

import tilelang  # noqa: E402
import tilelang.language as T  # noqa: E402

HBM_GBS = 1500.0
SHAPES = [("wq_b", 32768, 1280), ("ex_w1", 2304, 5120), ("ex_w2", 5120, 2304)]
BN, BK, THREADS = 64, 64, 128


def make_kernel(n: int, k: int):
    """One N-block per CTA; K streamed in BK chunks with 2-stage pipelining."""
    NS = BK // 32

    @tilelang.jit(out_idx=[-1])
    def build():
        @T.prim_func
        def main(
            X: T.Tensor((1, k), "bfloat16"),
            W: T.Tensor((n, k), "float8_e4m3"),
            S: T.Tensor((n // 32, k // 32), "float32"),
            Out: T.Tensor((1, n), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(n, BN), threads=THREADS) as bx:
                acc = T.alloc_fragment((BN, BK), "float32")
                red = T.alloc_fragment((BN,), "float32")
                w_s = T.alloc_shared((BN, BK), "float8_e4m3")
                s_s = T.alloc_shared((BN // 32, NS), "float32")
                x_s = T.alloc_shared((BK,), "bfloat16")
                T.clear(acc)
                for ko in T.Pipelined(k // BK, num_stages=3):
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

    return build()


def make_split_kernel(n: int, k: int, split: int):
    """Split-K: each CTA owns a K slab, writes an fp32 partial (pass 1)."""
    NS = BK // 32
    KS = (k // split) // BK  # K chunks per slab (k, split chosen so it divides)

    @tilelang.jit(out_idx=[-1])
    def build():
        @T.prim_func
        def main(
            X: T.Tensor((1, k), "bfloat16"),
            W: T.Tensor((n, k), "float8_e4m3"),
            S: T.Tensor((n // 32, k // 32), "float32"),
            Part: T.Tensor((split, n), "float32"),
        ):
            with T.Kernel(T.ceildiv(n, BN), split, threads=THREADS) as (bx, bs):
                acc = T.alloc_fragment((BN, BK), "float32")
                red = T.alloc_fragment((BN,), "float32")
                w_s = T.alloc_shared((BN, BK), "float8_e4m3")
                s_s = T.alloc_shared((BN // 32, NS), "float32")
                x_s = T.alloc_shared((BK,), "bfloat16")
                T.clear(acc)
                for ko in T.Pipelined(KS, num_stages=3):
                    kk = bs * KS + ko
                    T.copy(W[bx * BN, kk * BK], w_s)
                    T.copy(S[bx * BN // 32, kk * NS], s_s)
                    T.copy(X[0, kk * BK], x_s)
                    for i, j in T.Parallel(BN, BK):
                        acc[i, j] += (
                            w_s[i, j].astype("float32")
                            * s_s[i // 32, j // 32]
                            * x_s[j].astype("float32")
                        )
                T.reduce_sum(acc, red, dim=1)
                T.copy(red, Part[bs, bx * BN])

        return main

    return build()


def make_reduce_kernel(n: int, split: int):
    """Pass 2: out[1, n] = sum_s Part[s, n] (bf16), tiny traffic vs the GEMV."""

    @tilelang.jit(out_idx=[-1])
    def build():
        @T.prim_func
        def main(Part: T.Tensor((split, n), "float32"), Out: T.Tensor((1, n), "bfloat16")):
            with T.Kernel(T.ceildiv(n, 1024), threads=128) as bx:
                acc = T.alloc_fragment((1024,), "float32")
                T.clear(acc)
                for i, s_ in T.Parallel(1024, split):
                    acc[i] += Part[s_, bx * 1024 + i]
                T.copy(acc, Out[0, bx * 1024])

        return main

    return build()


def make_batched_kernel(n: int, k: int, split: int, B: int):
    """B experts in one launch: grid (N blocks, experts, split-K).

    Small-N shapes (2304x5120 = 11.8 MB) starve a 512-CTA machine; putting the
    6 routed experts on the same grid multiplies parallelism by B without adding
    any HBM traffic (each expert's weights are read exactly once).
    """
    NS = BK // 32
    KS = (k // split) // BK

    @tilelang.jit(out_idx=[-1])
    def build():
        @T.prim_func
        def main(
            X: T.Tensor((1, k), "bfloat16"),
            W: T.Tensor((B, n, k), "float8_e4m3"),
            S: T.Tensor((B, n // 32, k // 32), "float32"),
            Part: T.Tensor((B, split, n), "float32"),
        ):
            with T.Kernel(T.ceildiv(n, BN), B, split, threads=THREADS) as (bx, be, bs):
                acc = T.alloc_fragment((BN, BK), "float32")
                red = T.alloc_fragment((BN,), "float32")
                w_s = T.alloc_shared((BN, BK), "float8_e4m3")
                s_s = T.alloc_shared((BN // 32, NS), "float32")
                x_s = T.alloc_shared((BK,), "bfloat16")
                T.clear(acc)
                for ko in T.Pipelined(KS, num_stages=3):
                    kk = bs * KS + ko
                    T.copy(W[be, bx * BN, kk * BK], w_s)
                    T.copy(S[be, bx * BN // 32, kk * NS], s_s)
                    T.copy(X[0, kk * BK], x_s)
                    for i, j in T.Parallel(BN, BK):
                        acc[i, j] += (
                            w_s[i, j].astype("float32")
                            * s_s[i // 32, j // 32]
                            * x_s[j].astype("float32")
                        )
                T.reduce_sum(acc, red, dim=1)
                T.copy(red, Part[be, bs, bx * BN])

        return main

    return build()


def time_wall(fn, iters: int = 100) -> float:
    for _ in range(10):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main() -> int:
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    print(f"tilelang {tilelang.__version__}, BN={BN} BK={BK} threads={THREADS}")
    print(f"{'shape':<7}{'n':>7}{'k':>6}{'bf16_us':>10}{'triton_us':>11}"
          f"{'TL_us':>10}{'TL GB/s':>9}{'vs bf16':>9}{'maxdiff':>9}"
          f"{'split':>6}{'SK_us':>9}{'SK GB/s':>9}{'SK diff':>9}"
          f"{'B6_us':>9}{'B6 GB/s':>9}{'B6 diff':>9}")

    ok = True
    for name, n, k in SHAPES:
        wq, ws, wb = make_weights(n, k, dev)
        x = torch.randn(1, k, device=dev, dtype=torch.bfloat16) * 0.1
        ref = torch.mm(x, wb.t())
        out = torch.empty((1, n), dtype=torch.bfloat16, device=dev)

        bf16_us = time_wall(lambda: torch.mm(x, wb.t()))

        def call_triton(BNK=64, BKK=128):
            _gemv_v2_kernel[(triton.cdiv(n, BNK),)](
                x, wq, ws, out, 1, n, k,
                x.stride(0), wq.stride(0), ws.stride(0), BN=BNK, BK=BKK,
            )

        triton_us = time_wall(call_triton)

        kern = make_kernel(n, k)
        tl_out = kern(x, wq, ws)
        diff = (tl_out.float() - ref.float()).abs().max().item()
        tl_us = time_wall(lambda: kern(x, wq, ws))
        gbs = n * k / tl_us / 1e3  # bytes / us -> GB/s

        # split-K variant: pick the smallest split that gives >= 512 CTAs
        n_cta = (n + BN - 1) // BN
        split = 1
        while n_cta * split < 512 and split < 16 and (k // split) % BK == 0 and (k // split) >= BK:
            split *= 2
        if split > 1:
            k1 = make_split_kernel(n, k, split)
            k2 = make_reduce_kernel(n, split)
            part = k1(x, wq, ws)
            k2(part)
            s_out = k2(part)
            s_diff = (s_out.float() - ref.float()).abs().max().item()
            s_us = time_wall(lambda: k2(k1(x, wq, ws)))
            s_gbs = n * k / s_us / 1e3
        else:
            s_us, s_gbs, s_diff = float("nan"), float("nan"), float("nan")

        # batched variant (B experts per launch) - only for the expert shapes
        b_us, b_gbs, b_diff = float("nan"), float("nan"), float("nan")
        if name.startswith("ex_"):
            B = 6
            wb_ = wq.unsqueeze(0).expand(B, n, k).contiguous()
            sb_ = ws.unsqueeze(0).expand(B, n // 32, k // 32).contiguous()
            kb_ = make_batched_kernel(n, k, split, B)
            pb = kb_(x, wb_, sb_)
            b_diff = (pb[0].float() - ref.float()).abs().max().item()
            b_us = time_wall(lambda: kb_(x, wb_, sb_))
            b_gbs = B * n * k / b_us / 1e3

        ok &= gbs <= HBM_GBS * 1.05
        print(f"{name:<7}{n:>7}{k:>6}{bf16_us:>10.1f}{triton_us:>11.1f}"
              f"{tl_us:>10.1f}{gbs:>9.0f}{bf16_us / tl_us:>9.2f}{diff:>9.4f}"
              f"{split:>6}{s_us:>9.1f}{s_gbs:>9.0f}{s_diff:>9.4f}"
              f"{b_us:>9.1f}{b_gbs:>9.0f}{b_diff:>9.4f}")

    print(f"\n[self-check] every GB/s <= {HBM_GBS:.0f} GB/s ceiling: {ok}")
    print("ALL PASS" if ok else "1 FAILED (implausible bandwidth)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
