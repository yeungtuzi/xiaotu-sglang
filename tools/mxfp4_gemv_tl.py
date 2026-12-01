#!/usr/bin/env python3
"""MXFP4 (e2m1 + e8m0 block-32) decode GEMV in TileLang.

Why hand-written: Triton cannot express this kernel. The payload is packed two
values per byte, so the eight nibbles of an int32 have to be spread into eight
consecutive k columns of a shared/register tile. Triton's tl.cat/interleave do not
produce that column order and a tl.where scatter costs O(BN*BK*NBW), which is why
every Triton variant stalled at ~190 GB/s (probe/packed_gemv_vC..vI_bench.py).
TileLang's T.Parallel can write the tile explicitly, so here the decode, the scale
multiply and the k-reduction all live in one fused kernel, with the weights read
straight from the checkpoint's packed bytes (no load-time conversion).

Design (mirrors tools/fp8_gemv_tl.py, which measures 985-1135 GB/s at M=1):
  * grid      = (N/BN, experts, split-K), BN=64 rows of experts, 32 packed bytes
                (= 64 k values) per chunk, so the float32 accumulator is
                (64, 64) = 4096 floats / 128 threads = 32 registers per thread,
                the budget that was measured not to spill on this GPU;
  * decode    = e2m1 magnitude evaluated as (1 + (m&1)/2) * 2^(m/2 - 1) with two
                special cases (m==0 -> 0, m==1 -> 0.5), sign from bit 3, all in
                integer ALU - no LUT gather, no global memory touched;
  * scales    = e8m0 uint8, one per 32 k x 32 n, multiplied in as 2^(s-127);
  * reduction = per-block partial sums into a (B, split, N) buffer, then a tiny
                second kernel adds the splits (same scheme as the fp8 path).

Traffic per expert: N*K/2 bytes payload + N*K/32 bytes scales = 17.7 MB for the
4608x5120 + 5120x2304 pair, i.e. half of an fp8 slot, with no conversion pass.
"""
import torch
import tilelang
import tilelang.language as T

BN = 64          # expert rows per block
BKB = 32         # packed bytes per chunk  (= 64 k values)
BK = 2 * BKB
THREADS = 128


def _dequant_expr(b, s):
    """e2m1 nibble b with e8m0 exponent s -> float32 value."""
    m = b & 7
    mag = (1.0 + (m & 1).astype("float32") * 0.5) * T.exp2((m >> 1).astype("float32") - 1.0)
    mag = T.if_then_else(m == 1, 0.5, mag)
    mag = T.if_then_else(m == 0, 0.0, mag)
    val = T.if_then_else((b >> 3) != 0, -mag, mag)
    return val * T.exp2(s.astype("float32") - 127.0)


def _batched_kernel(n: int, k: int, b: int, split: int):
    ns = BKB // 16           # scale columns covered by one chunk (16 bytes = 32 k)
    kb = k // 2              # packed bytes per row
    ks = (kb // split) // BKB

    @tilelang.jit(out_idx=[-1])
    def build():
        @T.prim_func
        def main(
            X: T.Tensor((1, k), "bfloat16"),
            P: T.Tensor((b, n, kb), "uint8"),
            S: T.Tensor((b, n // 32, k // 32), "uint8"),
            Part: T.Tensor((b, split, n), "float32"),
        ):
            with T.Kernel(T.ceildiv(n, BN), b, split, threads=THREADS) as (bx, be, bs):
                accA = T.alloc_fragment((BN, BKB), "float32")   # even k (low nibble)
                accB = T.alloc_fragment((BN, BKB), "float32")   # odd  k (high nibble)
                redA = T.alloc_fragment((BN,), "float32")
                redB = T.alloc_fragment((BN,), "float32")
                p_s = T.alloc_shared((BN, BKB), "uint8")
                s_s = T.alloc_shared((BN // 32, ns), "uint8")
                x_s = T.alloc_shared((BK,), "bfloat16")
                T.clear(accA)
                T.clear(accB)
                for ko in T.Pipelined(ks, num_stages=3):
                    kk = bs * ks + ko
                    T.copy(P[be, bx * BN, kk * BKB], p_s)
                    T.copy(S[be, bx * BN // 32, kk * ns], s_s)
                    T.copy(X[0, kk * BK], x_s)
                    # Two separate accumulators, one statement each: every buffer in
                    # the Parallel nest then has a single affine index pattern, which
                    # is what TileLang's layout inference requires (a stride-2 store
                    # into one buffer is rejected: CanProveEqual(|scale|, 1)).
                    for i, j in T.Parallel(BN, BKB):
                        by = p_s[i, j]
                        sc = s_s[i // 32, j // 16]
                        accA[i, j] += _dequant_expr(by & 15, sc) * x_s[2 * j].astype("float32")
                        accB[i, j] += _dequant_expr(by >> 4, sc) * x_s[2 * j + 1].astype("float32")
                sA = T.alloc_shared((BN, BKB), "float32")
                sB = T.alloc_shared((BN, BKB), "float32")
                T.copy(accA, sA)
                T.copy(accB, sB)
                T.reduce_sum(sA, redA, dim=1, clear=True)
                T.reduce_sum(sB, redB, dim=1, clear=True)
                for i in T.Parallel(BN):
                    Part[be, bs, bx * BN + i] = redA[i] + redB[i]

        return main

    return build()


def _reduce_kernel(n: int, split: int, b: int):
    @tilelang.jit(out_idx=[-1])
    def build():
        @T.prim_func
        def main(Part: T.Tensor((b, split, n), "float32"), Out: T.Tensor((b, 1, n), "bfloat16")):
            with T.Kernel(b, T.ceildiv(n, 1024), threads=128) as (be, bx):
                acc = T.alloc_fragment((1024,), "float32")
                for i in T.Parallel(1024):
                    acc[i] = 0.0
                    for s_ in T.serial(split):
                        acc[i] += Part[be, s_, bx * 1024 + i]
                for i in T.Parallel(1024):
                    if bx * 1024 + i < n:
                        Out[be, 0, bx * 1024 + i] = acc[i].astype("bfloat16")

        return main

    return build()


def mxfp4_gemv_batched(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor,
                       out: torch.Tensor = None, split: int = 1):
    """x [1,K] bf16, packed [B,N,K/2] uint8, scales [B,N/32,K/32] uint8 -> [B,1,N] bf16."""
    b, n, kb = packed.shape
    k = kb * 2
    # Part is declared with out_idx=[-1], so the kernel allocates and returns it.
    part = _batched_kernel(n, k, b, split)(x, packed, scales)
    out_t = _reduce_kernel(n, split, b)(part)
    if out is not None:
        out.copy_(out_t)
        return out
    return out_t


# ---------------------------------------------------------------------------
# MMA formulation (the only one validated as numerically sound on MUSA)
# ---------------------------------------------------------------------------
def _mma_kernel(n: int, k: int, bn: int, kb: int = 64, m_pad: int = 16,
                threads: int = 128, stages: int = 3):
    """out[0, n] = x[0, k] @ W[n, k].T with W stored as mxfp4 (packed uint8 + e8m0).

    Same skeleton as tools/fp8_gemv_tl.py::_mma_kernel, which is the only formulation
    in that module that writes back every row on MUSA - a fragment accumulator with
    T.reduce_sum silently drops rows (row 0 and everything past the first warp came
    back wrong in probe/tl4_diag4.py). Here the packed bytes are decoded straight into
    a bf16 shared tile and handed to T.gemm; x is padded to m_pad rows so the MMA has a
    legal shape and row 0 carries the answer.
    """
    nkb = k // kb
    nb_byte = kb // 2
    nblk_s = kb // 32

    @tilelang.jit(out_idx=[-1])
    def build():
        @T.prim_func
        def main(
            X: T.Tensor((m_pad, k), "bfloat16"),
            P: T.Tensor((n, k // 2), "uint8"),
            S: T.Tensor((n // 32, k // 32), "uint8"),
            Out: T.Tensor((1, n), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(n, bn), threads=threads) as bx:
                acc = T.alloc_fragment((m_pad, bn), "float32")
                part = T.alloc_fragment((m_pad, bn), "float32")
                x_s = T.alloc_shared((m_pad, kb), "bfloat16")
                w_s = T.alloc_shared((kb, bn), "bfloat16")
                p_s = T.alloc_shared((bn, nb_byte), "uint8")
                sg_s = T.alloc_shared((bn // 32, nblk_s), "uint8")
                T.clear(acc)
                for kk in T.Pipelined(nkb, num_stages=stages):
                    T.copy(X[0, kk * kb], x_s)
                    # bulk, vectorisable copies first: one contiguous 32-byte row per
                    # output row. Decoding straight from global (the previous version)
                    # was 41 ms/launch because the i//2 index defeats vectorisation.
                    T.copy(P[bx * bn, kk * nb_byte], p_s)
                    T.copy(S[bx * bn // 32, kk * nblk_s], sg_s)
                    for i, j in T.Parallel(kb, bn):
                        by = p_s[j, i // 2].astype("int32")
                        nib = (by >> ((i % 2) * 4)) & 0xF
                        m = nib & 0x7
                        mag = T.if_then_else(
                            m == 0, T.float32(0.0),
                            T.if_then_else(
                                m == 1, T.float32(0.5),
                                (T.float32(1.0) + T.float32(0.5) * (m & 1).astype("float32"))
                                * T.exp2((m >> 1).astype("float32") - T.float32(1.0))))
                        sgn = T.if_then_else((nib & 0x8) != 0, T.float32(-1.0), T.float32(1.0))
                        e = sg_s[j // 32, i // 32]
                        w_s[i, j] = (mag * sgn * T.exp2(e.astype("float32") - T.float32(127.0))).astype("bfloat16")
                    T.clear(part)
                    T.gemm(x_s, w_s, part)
                    for i, j in T.Parallel(m_pad, bn):
                        acc[i, j] += part[i, j]
                for j in T.Parallel(bn):
                    Out[0, bx * bn + j] = acc[0, j].astype("bfloat16")

        return main

    return build()


def mxfp4_gemv_mma(x_bf16: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor,
                   bn: int = 128, kb: int = 64, stages: int = 3) -> torch.Tensor:
    """x [1, k] bf16, packed [n, k//2] uint8, scales [n//32, k//32] uint8 -> [1, n] bf16."""
    n = packed.shape[0]
    k = x_bf16.shape[1]
    x_pad = torch.zeros(16, k, dtype=x_bf16.dtype, device=x_bf16.device)
    x_pad[0] = x_bf16[0]
    return _mma_kernel(n, k, bn, kb, stages=stages)(x_pad, packed.contiguous(), scales.contiguous())
