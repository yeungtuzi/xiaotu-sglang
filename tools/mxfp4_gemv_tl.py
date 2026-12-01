#!/usr/bin/env python3
"""MXFP4 (e2m1 + e8m0 block-32) decode GEMV in TileLang, weights stay 4-bit.

Goal: halve the VRAM per resident expert against the fp8-block32 path (17.7 MB vs
35.4 MB for ds41f's routed shapes) while losing no speed, since decode compute is
idle and only the bytes matter.

Design notes (all of them learned from tools/fp8_gemv_tl.py, which reaches
985-1135 GB/s at M=1 on this GPU):

* **Weights are stored transposed as (k//2, n) uint8.** The packed payload of one
  k-block then sits in 16 *rows* of n contiguous bytes, so ``T.copy`` of a
  (nb_byte, bn) tile is a bulk vectorisable copy. Storing them as (n, k//2)
  instead makes every decode read stride 32 bytes and cost a 32-way bank
  conflict plus no vectorisation (measured: 40 ms/launch, 500x off the floor).
* **kb is exactly the scale block (32)**, exactly like the fp8 module. That lets
  the e8m0 factor be applied to the *accumulator* once per iteration instead of
  to every weight element, so there is no per-element ``exp2``.
* **The e2m1 magnitude is built from bits, not a table and not exp2.** For
  m = nib & 7 >= 2 the value is 2^(m//2 - 1) * (1 + 0.5*(m&1)), whose bf16
  encoding is ``((126 + (m//2)) << 7) | ((m & 1) << 6)``; m == 1 is 0.5 and
  m == 0 is 0. Sign is bit 3.
* ``T.gemm`` (x replicated across m_pad=16 rows) is used instead of a fragment
  accumulator plus ``T.reduce_sum`` because the latter writes back only part of
  the output on MUSA - the defect documented in tools/fp8_gemv_tl.py.

Not used: ``from __future__ import annotations`` (TileLang resolves the type hints
eagerly and string annotations break it).
"""
import os

import torch
import tilelang
import tilelang.language as T

BN = int(os.environ.get("XTS_MXFP4_TL_BN", "128"))
KB = 32
MPAD = 16
THREADS = int(os.environ.get("XTS_MXFP4_TL_THREADS", "128"))
STAGES = int(os.environ.get("XTS_MXFP4_TL_STAGES", "3"))


def _mma_kernel(n: int, k: int, b: int = 1, bn: int = BN, threads: int = THREADS,
                stages: int = STAGES, m_pad: int = MPAD):
    """out[0, N] = sum_k x[k] * w[N, k], with w re-synthesised from mxfp4."""
    nkb = k // KB
    nb_byte = KB // 2

    @tilelang.jit(out_idx=[-1])
    def build():
        @T.prim_func
        def main(
            X: T.Tensor((b, m_pad, k), "bfloat16"),
            PT: T.Tensor((b, k // 2, n), "uint8"),
            S: T.Tensor((b, n // 32, nkb), "float32"),
            Out: T.Tensor((b, 1, n), "bfloat16"),
        ):
            nb = T.ceildiv(n, bn)
            with T.Kernel(b * nb, threads=threads) as pid:
                be = pid // nb
                bx = pid % nb
                acc = T.alloc_fragment((m_pad, bn), "float32")
                part = T.alloc_fragment((m_pad, bn), "float32")
                x_s = T.alloc_shared((m_pad, KB), "bfloat16")
                w_s = T.alloc_shared((KB, bn), "bfloat16")
                p_s = T.alloc_shared((nb_byte, bn), "uint8")
                s_s = T.alloc_shared((bn // 32,), "float32")
                T.clear(acc)
                for kk in T.Pipelined(nkb, num_stages=stages):
                    for _j in T.Parallel(bn // 32):
                        s_s[_j] = S[be, bx * bn // 32 + _j, kk]
                    T.copy(X[be, 0, kk * KB], x_s)
                    T.copy(PT[be, kk * nb_byte, bx * bn], p_s)
                    for i, j in T.Parallel(KB, bn):
                        by = p_s[i // 2, j].astype("int32")
                        nib = (by >> ((i % 2) * 4)) & 0xF
                        m = nib & 0x7
                        bits = T.if_then_else(
                            m >= 2,
                            ((126 + (m >> 1)) << 7) | ((m & 1) << 6),
                            T.if_then_else(m == 1, 0x3F00, 0),
                        ) | ((nib & 0x8) << 12)
                        w_s[i, j] = T.reinterpret(bits.astype("uint16"), "bfloat16")
                    T.clear(part)
                    T.gemm(x_s, w_s, part)
                    for i, j in T.Parallel(m_pad, bn):
                        acc[i, j] += part[i, j] * s_s[j // 32]
                for j in T.Parallel(bn):
                    Out[be, 0, bx * bn + j] = acc[0, j].astype("bfloat16")

        return main

    return build()


def prepare(weights_packed: torch.Tensor, scales_u8: torch.Tensor):
    """(E, N, K//2) uint8 + (E, N, K//32) e8m0 -> transposed payload + float scale.

    Layout-only work done once at load: the 4-bit payload keeps its original bits,
    it is merely transposed so the decode loop can read it contiguously.
    """
    e, n, _ = weights_packed.shape
    pt = weights_packed.transpose(1, 2).contiguous()          # (E, K//2, N)
    s = torch.exp2(scales_u8.to(torch.float32) - 127.0)       # (E, N//32, K//32)
    return pt, s


def mxfp4_gemv_batched(x: torch.Tensor, pt: torch.Tensor, s: torch.Tensor,
                       bn: int = BN) -> torch.Tensor:
    """x (b, K) bf16; pt (b, K//2, N) uint8; s (b, N//32, K//32) float32 -> (b, N)."""
    b, k = x.shape
    n = pt.shape[2]
    x_pad = torch.zeros(b, MPAD, k, dtype=torch.bfloat16, device=x.device)
    x_pad[:, 0] = x
    return _mma_kernel(n, k, b, bn)(x_pad, pt, s)[:, 0]
