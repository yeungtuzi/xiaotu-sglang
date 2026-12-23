#!/usr/bin/env python3
"""Minimal repro (single shape per process): fp8 GEMV, is it wrong or does it fault?

Kernels under test, all with N=256 and K from argv (one process per K because a
MUSA fault poisons the context):

  dequant_gemm : read fp8 tile -> dequantise into bf16 shared -> bf16 T.gemm
  fp8_gemm     : feed fp8 straight into T.gemm, apply the per-32 scale to the result

Checks, in this order: (1) is every output row actually written (run twice with
different x), (2) is the arithmetic right (float64 reference), (3) does it fault.

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 -u probe/tl_fp8_minrepro.py 32
"""

import sys

import torch
import tilelang
import tilelang.language as T

N = 256
M_PAD = 16
THREADS = 128


def dequant_gemm(n: int, k: int, bn: int = 64, kb: int = 32):
    """kb = K step = one scale block; scale is 2-D (row groups, k blocks)."""
    nkb = k // kb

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
                x_s = T.alloc_shared((M_PAD, kb), "bfloat16")
                w_q = T.alloc_shared((bn, kb), "float8_e4m3")
                w_d = T.alloc_shared((bn, kb), "bfloat16")
                s_s = T.alloc_shared((bn // 32,), "float32")
                T.clear(acc)
                for ko in T.Pipelined(nkb, num_stages=2):
                    # scalar start indices make T.copy infer a contiguous run,
                    # not a 2-D tile; slice explicitly instead
                    T.copy(X[0:M_PAD, ko * kb:ko * kb + kb], x_s)
                    T.copy(W[bx * bn:bx * bn + bn, ko * kb:ko * kb + kb], w_q)
                    for _j in T.Parallel(bn // 32):
                        s_s[_j] = S[bx * bn // 32 + _j, ko]
                    for i, j in T.Parallel(bn, kb):
                        w_d[i, j] = (w_q[i, j].astype("float32") * s_s[i // 32]).astype("bfloat16")
                    T.gemm(x_s, w_d, acc, transpose_B=True)
                for i, j in T.Parallel(M_PAD, bn):
                    Out[i, bx * bn + j] = acc[i, j].astype("bfloat16")

        return main

    return factory()


def dequant_gemm_global(n: int, k: int, bn: int = 64, kb: int = 32):
    """Same maths, but the fp8 tile is read straight from global memory into the
    dequant loop - no fp8 shared buffer (the fp8 shared layout emitted an
    "unknown matrix layout for swizzle" warning, so it is the prime suspect)."""
    nkb = k // kb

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
                x_s = T.alloc_shared((M_PAD, kb), "bfloat16")
                w_d = T.alloc_shared((bn, kb), "bfloat16")
                s_s = T.alloc_shared((bn // 32,), "float32")
                T.clear(acc)
                for ko in T.Pipelined(nkb, num_stages=2):
                    T.copy(X[0:M_PAD, ko * kb:ko * kb + kb], x_s)
                    for _j in T.Parallel(bn // 32):
                        s_s[_j] = S[bx * bn // 32 + _j, ko]
                    for i, j in T.Parallel(bn, kb):
                        w_d[i, j] = (
                            W[bx * bn + i, ko * kb + j].astype("float32") * s_s[i // 32]
                        ).astype("bfloat16")
                    T.gemm(x_s, w_d, acc, transpose_B=True)
                for i, j in T.Parallel(M_PAD, bn):
                    Out[i, bx * bn + j] = acc[i, j].astype("bfloat16")

        return main

    return factory()


def run_case(name, kern, xs, wq, sk, refs, dev):
    xp = [torch.zeros(M_PAD, xs[0].shape[1], dtype=torch.bfloat16) for _ in range(2)]
    for i in range(2):
        xp[i][0] = xs[i][0]
    try:
        o1 = kern(xp[0].to(dev), wq.to(dev), sk.to(dev)).float().cpu()
        torch.musa.synchronize()
        o2 = kern(xp[1].to(dev), wq.to(dev), sk.to(dev)).float().cpu()
        torch.musa.synchronize()
    except Exception as exc:  # noqa: BLE001
        print(f"{name}: FAILED {type(exc).__name__}: {str(exc)[:70]}", flush=True)
        return
    r = refs[0][0]
    rel = (o1[0] - r).abs().max().item() / r.abs().max().item()
    written = int((o1[0] != o2[0]).sum().item())
    print(f"{name}: written={written}/{N} rel_err={rel:.3e}", flush=True)


def main() -> int:
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    print(f"--- K={k} ---", flush=True)
    g = torch.Generator(device="cpu").manual_seed(1)
    w = torch.randn(N, k, generator=g) * 0.02
    wq = w.to(torch.float8_e4m3fn)
    nkb = k // 32
    sk = (w.view(N // 32, 32, nkb, 32).abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-8)
    w64 = (wq.float().double().view(N // 32, 32, nkb, 32) * sk.double()[:, None, :, None]).reshape(N, k)
    xs = [(torch.randn(1, k, generator=g) * 0.1).bfloat16() for _ in range(2)]
    refs = [(x.double() @ w64.t()).float() for x in xs]

    run_case("dequant+bf16gemm", dequant_gemm(N, k), xs, wq, sk.float(), refs, dev)
    run_case("dequant-global", dequant_gemm_global(N, k), xs, wq, sk.float(), refs, dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
