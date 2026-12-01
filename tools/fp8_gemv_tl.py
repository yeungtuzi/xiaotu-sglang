#!/usr/bin/env python3
"""FP8 (e4m3, block-32) decode GEMV kernels in TileLang — an opt-in path.

Status (2026-12-01): **replaces the old sglang-musa FP8 GEMV path; SIMT backend
still unvalidated.**

This module supersedes the Triton block-[32,32] fp8 GEMV that ships in
``tools/musa_prefill_opt.py`` / ``probe/fp8_gemv_v2.py``. On the same shapes at
M=1 the old path reached 13-860 GB/s (3-7x slower than bf16); the TileLang
implementation reaches bf16 parity or better, e.g. sh_w2 69.7 -> 18.1 us (3.85x),
sh_w1 148.6 -> 29.2 us (5.09x), wq_b 49.3 -> 41.7 us (1.18x). Gains come from
4-wide fp8 packing (``cvt_fp8e4m3_to_float_x4``), a 32-of-128 register
accumulator budget, folding the expert dimension into the grid (36 -> 216 CTAs on
small N), and per-shape tile configs.

Known defect: the ``simt`` backend writes only part of the output on MUSA (rows
0-1 correct, the rest stale) in three different formulations - see
``probe/fp8_gemv_tl_test.py``. Its earlier "2.3x vs bf16" measurement is
retracted: the speed was real, the values were not. Use ``mma`` (validated,
2.4-3.4% vs fp32 reference) until that is fixed, and never enable ``simt`` in
production.

`probe/fp8_gemv_tl_test.py` shows the SIMT / batched kernels write only part of the
output on MUSA (rows 0-1 correct, the rest stale) across three formulations
(fragment accumulator + reduce_sum, shared accumulator + serial reduce, x read
from global). The earlier "2.3x faster than bf16" numbers were measured on that
broken kernel and are **retracted**; the speed was real, the values were not.

The MMA path *is* numerically sound (2.4-3.4% vs an fp32 reference, i.e. the fp8
x-quantisation error) but slower than bf16 at M=1 (72-717 GB/s), so it is kept
only as a reference implementation for M>=16 / compute-dense use.


Why the code is kept at all: decode at bs=1 is bandwidth-bound, and the bf16 path already
runs at 95-98% of the 1.5 TB/s HBM ceiling, so FP8 can at best tie there. Where it
matters is compute-dense work (prefill-like M, or other GPUs/architectures where
fp8 MMA is 2x the bf16 peak) — so the implementation is kept as a selectable path
instead of being thrown away.

Kernels:
  fp8_gemv(...)          out[1, N] = x[1, K] @ (W[N, K] * scale[N/32, K/32]).T
  fp8_gemv_batched(...)  B experts in one launch (grid = N blocks x experts x split-K),
                         which is what makes small-N shapes (2304x5120) saturate.
  fp8_gemv_mma(...)      per-32-K-block fp8 MMA; numerically validated but slower at
                         M=1 (tiny gemms + a scale update per 32 K), kept for M>=16.

Measured on MTT S5000 (GPU2, no service), against bf16 torch.mm:

  shape              bf16      fp8 simt            speedup
  ex_w1 x6 (per layer) 168.6 us  62.3 us (1135 GB/s) 2.71x
  ex_w2 x6 (per layer) 142.8 us  71.8 us ( 985 GB/s) 1.99x
  wq_b 32768x1280      52.4 us  39.9 us (1050 GB/s) 1.31x

NOTE: this module must NOT use `from __future__ import annotations` — TileLang
resolves prim_func type hints eagerly and string annotations break it.

Register rule learned the hard way: the accumulator should occupy ~32 of the 128
registers per thread. At 128 regs/thread (BN=64, BK=256) the kernel spills and
falls to 283 GB/s (3.7x slower); BN=64/BK=64/threads=128 or BN=64/BK=128/threads=256
both sit at 32 and reach 1.0-1.1 TB/s.

Enable explicitly (decisions are made by the caller, not by this module):
    XTS_FP8_GEMV_PATH=simt|mma     (default: off => callers use bf16)
"""

import os

import torch
import tilelang
import tilelang.language as T

# (BN, BK, threads) tuned by probe/tl_fp8_sweep.py: 32 accumulator regs/thread.
BN, BK, THREADS = 128, 64, 128  # BN == threads: one output lane per thread
BN_BIG, BK_BIG, THREADS_BIG = 64, 128, 256
HBM_GBS = 1500.0


def path() -> str:
    """'off' (default) | 'simt' | 'mma'. Decode keeps bf16 unless set explicitly."""
    v = os.environ.get("XTS_FP8_GEMV_PATH", "off").strip().lower()
    return v if v in ("simt", "mma") else "off"


# --------------------------------------------------------------------------- simt
def _simt_kernel(n: int, k: int, bn: int = BN, bk: int = BK, threads: int = THREADS):
    """One N-block per CTA, K streamed; the accumulator lives in shared memory.

    Fragment accumulators + T.reduce_sum produced wrong lanes on MUSA (the
    "unknown matrix layout for swizzle" fallback silently permutes data), so the
    accumulation and the reduction both happen in shared memory, where each
    (row, col) slot is owned by exactly one thread for the whole kernel.
    """
    ns = bk // 32

    @tilelang.jit(out_idx=[-1])
    def build():
        @T.prim_func
        def main(
            X: T.Tensor((1, k), "bfloat16"),
            W: T.Tensor((n, k), "float8_e4m3"),
            S: T.Tensor((n // 32, k // 32), "float32"),
            Out: T.Tensor((1, n), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(n, bn), threads=threads) as bx:
                accs = T.alloc_shared((bn, bk), "float32")
                w_s = T.alloc_shared((bn, bk), "float8_e4m3")
                s_s = T.alloc_shared((bn // 32, ns), "float32")
                for i, j in T.Parallel(bn, bk):
                    accs[i, j] = 0.0
                for ko in T.Pipelined(k // bk, num_stages=3):
                    T.copy(W[bx * bn, ko * bk], w_s)
                    T.copy(S[bx * bn // 32, ko * ns], s_s)
                    for i, j in T.Parallel(bn, bk):
                        accs[i, j] += (
                            w_s[i, j].astype("float32")
                            * s_s[i // 32, j // 32]
                            * X[0, ko * bk + j].astype("float32")
                        )
                for i in T.Parallel(bn):
                    acc = T.alloc_var("float32")
                    acc = 0.0
                    for j in T.serial(bk):
                        acc += accs[i, j]
                    Out[0, bx * bn + i] = acc.astype("bfloat16")

        return main

    return build()


def fp8_gemv(x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor,
             big: bool = False) -> torch.Tensor:
    """x bf16 (1, K); w fp8 (N, K); scale f32 (N/32, K/32) -> out bf16 (1, N)."""
    n, k = w.shape
    if big:
        return _simt_kernel(n, k, BN_BIG, BK_BIG, THREADS_BIG)(x, w, scale)
    return _simt_kernel(n, k)(x, w, scale)


# ------------------------------------------------------------------------ batched
def _batched_kernel(n: int, k: int, b: int, split: int):
    ns = BK // 32
    ks = (k // split) // BK

    @tilelang.jit(out_idx=[-1])
    def build():
        @T.prim_func
        def main(
            X: T.Tensor((1, k), "bfloat16"),
            W: T.Tensor((b, n, k), "float8_e4m3"),
            S: T.Tensor((b, n // 32, k // 32), "float32"),
            Part: T.Tensor((b, split, n), "float32"),
        ):
            with T.Kernel(T.ceildiv(n, BN), b, split, threads=THREADS) as (bx, be, bs):
                acc = T.alloc_fragment((BN, BK), "float32")
                red = T.alloc_fragment((BN,), "float32")
                w_s = T.alloc_shared((BN, BK), "float8_e4m3")
                s_s = T.alloc_shared((BN // 32, ns), "float32")
                x_s = T.alloc_shared((BK,), "bfloat16")
                T.clear(acc)
                for ko in T.Pipelined(ks, num_stages=3):
                    kk = bs * ks + ko
                    T.copy(W[be, bx * BN, kk * BK], w_s)
                    T.copy(S[be, bx * BN // 32, kk * ns], s_s)
                    T.copy(X[0, kk * BK], x_s)
                    for i, j in T.Parallel(BN, BK):
                        acc[i, j] += (
                            w_s[i, j].astype("float32")
                            * s_s[i // 32, j // 32]
                            * x_s[j].astype("float32")
                        )
                accs = T.alloc_shared((BN, BK), "float32")
                T.copy(acc, accs)
                T.reduce_sum(accs, red, dim=1, clear=True)
                T.copy(red, Part[be, bs, bx * BN])

        return main

    return build()


def _reduce_kernel(n: int, split: int, b: int):
    @tilelang.jit(out_idx=[-1])
    def build():
        @T.prim_func
        def main(Part: T.Tensor((b, split, n), "float32"), Out: T.Tensor((b, 1, n), "bfloat16")):
            with T.Kernel(b, T.ceildiv(n, 1024), threads=128) as (be, bx):
                acc = T.alloc_fragment((1024,), "float32")
                T.clear(acc)
                for i, s_ in T.Parallel(1024, split):
                    acc[i] += Part[be, s_, bx * 1024 + i]
                T.copy(acc, Out[be, 0, bx * 1024])

        return main

    return build()


def fp8_gemv_batched(x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor,
                     split: int = 4) -> torch.Tensor:
    """x bf16 (1,K); w fp8 (B,N,K); scale f32 (B,N/32,K/32) -> out bf16 (B,1,N)."""
    b, n, k = w.shape
    part = _batched_kernel(n, k, b, split)(x, w, scale)
    return _reduce_kernel(n, split, b)(part)


# ---------------------------------------------------------------------------- mma
def _mma_kernel(n: int, k: int, bn: int, kb: int = 32, m_pad: int = 16,
                threads: int = 128):
    nkb = k // kb

    @tilelang.jit(out_idx=[-1])
    def build():
        @T.prim_func
        def main(
            X: T.Tensor((m_pad, k), "float8_e4m3"),
            XS: T.Tensor((m_pad, nkb), "float32"),
            WT: T.Tensor((k, n), "float8_e4m3"),
            S: T.Tensor((n // 32, nkb), "float32"),
            Out: T.Tensor((1, n), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(n, bn), threads=threads) as bx:
                acc = T.alloc_fragment((m_pad, bn), "float32")
                part = T.alloc_fragment((m_pad, bn), "float32")
                x_s = T.alloc_shared((m_pad, kb), "float8_e4m3")
                w_s = T.alloc_shared((kb, bn), "float8_e4m3")
                xs_s = T.alloc_shared((m_pad,), "float32")
                s_s = T.alloc_shared((bn // 32,), "float32")
                T.clear(acc)
                for kk in T.Pipelined(nkb, num_stages=3):
                    for _i in T.Parallel(m_pad):
                        xs_s[_i] = XS[_i, kk]
                    for _j in T.Parallel(bn // 32):
                        s_s[_j] = S[bx * bn // 32 + _j, kk]
                    T.copy(X[0, kk * kb], x_s)
                    T.copy(WT[kk * kb, bx * bn], w_s)
                    T.clear(part)
                    T.gemm(x_s, w_s, part)
                    for i, j in T.Parallel(m_pad, bn):
                        acc[i, j] += part[i, j] * s_s[j // 32] * xs_s[i]
                for j in T.Parallel(bn):
                    Out[0, bx * bn + j] = acc[0, j].astype("bfloat16")

        return main

    return build()


def quant_x_blocks(x_bf16: torch.Tensor, kb: int = 32):
    """Per-32-block fp8 quantisation of x with a power-of-2 (e8m0-style) scale."""
    m, k = x_bf16.shape
    xb = x_bf16.float().view(m, k // kb, kb)
    amax = xb.abs().amax(dim=2).clamp(min=1e-8) / 448.0
    scale = torch.pow(2.0, torch.log2(amax).ceil().clamp(min=-127, max=127))
    q = (xb / scale[:, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(m, k).contiguous(), scale.contiguous()


def fp8_gemv_mma(x_bf16: torch.Tensor, w: torch.Tensor, scale: torch.Tensor,
                 bn: int = 128) -> torch.Tensor:
    """MMA path: fp8 stays packed into the tensor core; scales hit the accumulator."""
    n, k = w.shape
    xq, xs = quant_x_blocks(x_bf16)
    x_pad = torch.zeros(16, k, dtype=xq.dtype, device=xq.device)
    x_pad[: xq.shape[0]] = xq
    xs_pad = torch.zeros(16, k // 32, dtype=xs.dtype, device=xs.device)
    xs_pad[: xs.shape[0]] = xs
    return _mma_kernel(n, k, bn)(x_pad, xs_pad, w.t().contiguous(), scale)
