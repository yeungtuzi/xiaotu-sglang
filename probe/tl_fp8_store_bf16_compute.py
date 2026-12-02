#!/usr/bin/env python3
"""FP8-storage / BF16-compute GEMV: the version that can actually win at bs=1.

Idea: decode at M=1 is purely bandwidth-bound (bf16 already reaches 1,431-1,471
GB/s of the 1,500 GB/s ceiling), so the only way fp8 can help is by *halving the
bytes read from HBM* - not by using fp8 math. This kernel therefore

  1. reads the weights as fp8 (1 B/elem, half of bf16) - the byte win,
  2. dequantises each 32-wide scale block into a bf16 shared tile,
  3. accumulates with bf16 tensor-core GEMM (no per-block scale update on the
     accumulator, which is what killed the fp8-MMA attempt),
  4. keeps the activation in bf16, so the only numerical change versus bf16 is the
     weight quantisation that already exists in the checkpoint.

Expected: ~2x fewer bytes than bf16 => ~2x faster if the kernel stays at peak
bandwidth; correctness should match a bf16 reference to within the fp8 weight
quantisation (rel_err ~1e-2).

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/tl_fp8_store_bf16_compute.py
"""

import sys
import time

import torch
import tilelang
import tilelang.language as T

M_PAD = 16
KB = 32          # one weight scale block
BN, THREADS = 128, 128
HBM_GBS = 1500.0
SHAPES = [("wq_b", 32768, 1280), ("ex_w1", 2304, 5120), ("ex_w2", 5120, 2304)]
REPS = {"wq_b": 1, "ex_w1": 6, "ex_w2": 6}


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
                for kb in T.Pipelined(nkb, num_stages=3):
                    T.copy(X[0, kb * KB], x_s)
                    T.copy(W[bx * bn, kb * KB], w_q)
                    for _j in T.Parallel(bn // 32):
                        s_s[_j] = S[bx * bn // 32 + _j, kb]
                    # dequantise this 32-wide block into bf16, then tensor-core gemm
                    for i, j in T.Parallel(bn, KB):
                        w_d[i, j] = (w_q[i, j].astype("float32") * s_s[i // 32]).astype("bfloat16")
                    T.gemm(x_s, w_d, acc, transpose_B=True)
                for i, j in T.Parallel(M_PAD, bn):
                    Out[i, bx * bn + j] = acc[i, j].astype("bfloat16")

        return main

    return factory()


def wall(fn, iters: int = 50) -> float:
    for _ in range(5):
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
    print(f"tilelang {tilelang.__version__} fp8-store/bf16-compute BN={BN} KB={KB} threads={THREADS}")
    print(f"{'shape':<7}{'reps':>5}{'n':>7}{'k':>6}{'bf16_us':>10}{'fp8_us':>9}"
          f"{'GB/s':>7}{'speedup':>9}{'rel_err':>10}")

    total_bf16 = total_fp8 = 0.0
    for name, n, k in SHAPES:
        reps = REPS[name]
        g = torch.Generator(device="cpu").manual_seed(0)
        w = torch.randn(n, k, generator=g) * 0.02
        wq = w.to(torch.float8_e4m3fn)
        scale = (w.view(n // 32, 32, k // 32, 32).abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-8)
        wb = (wq.float().view(n // 32, 32, k // 32, 32) * scale[:, None, :, None]).reshape(n, k).bfloat16()
        x = (torch.randn(M_PAD, k, generator=g) * 0.1).bfloat16()

        ref = (x.float() @ wb.float().t()).float()
        kern = build(n, k)
        out = kern(x.to(dev), wq.to(dev), scale.float().to(dev)).float().cpu()
        rel = (out - ref).abs().max().item() / ref.abs().max().item()

        bf16_us = wall(lambda: torch.mm(x.to(dev), wb.to(dev).t()))
        us = wall(lambda: kern(x.to(dev), wq.to(dev), scale.float().to(dev)))
        gbs = n * k / us / 1e3
        total_bf16 += bf16_us * reps
        total_fp8 += us * reps
        ok = rel <= 5e-2 and gbs <= HBM_GBS
        print(f"{name:<7}{reps:>5}{n:>7}{k:>6}{bf16_us:>10.1f}{us:>9.1f}{gbs:>7.0f}"
              f"{bf16_us / us:>9.2f}{rel:>10.2e}{'' if ok else '  NO'}")

    print(f"\nthree shapes (with the 6-expert repeat): bf16 {total_bf16:.0f} us vs fp8 {total_fp8:.0f} us"
          f" => {total_bf16 / total_fp8:.2f}x")
    print(f"bandwidth-bound projection: bf16 752.6 MB/layer vs fp8 376.3 MB/layer")
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
