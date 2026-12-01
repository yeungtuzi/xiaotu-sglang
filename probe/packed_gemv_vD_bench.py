#!/usr/bin/env python3
"""Variant D = C + (1) scale hoisted to the 32-element group + (2) one reduce per int32.

C (bit-constructed fp16 dequant, no LUT) reached 560.9 us vs v1's 603.4 us but only
189 GB/s because of two leftovers: the scale multiply happened per element, and each
byte triggered its own tl.sum reduction. D accumulates eight nibbles of one int32 into a
per-row fragment first, multiplies the group by its shared scale once, and reduces once.

e2m1 -> fp16 uses the project's existing bit trick (probe/test_pair_gemv3.py `_deq`).
"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _deq(nib):
    m = nib & 0x7
    sgn = (nib >> 3) & 0x1
    bits = ((14 + (m >> 1)) << 10) | ((m & 1) << 9)
    v = tl.where(m >= 2, bits, tl.where(m == 1, 0x3800, 0)) | (sgn << 15)
    return v.to(tl.uint16).to(tl.float16, bitcast=True)


@triton.jit
def _gemv_vD(p32_ptr, s_ptr, x_ptr, e_ptr, o_ptr,
             K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, NW: tl.constexpr):
    slot = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(e_ptr + slot).to(tl.int64)
    rn = nb * BM + tl.arange(0, BM)
    acc = tl.zeros((BM,), dtype=tl.float32)
    pbase = e * N * (K // 4) + rn * (K // 4)
    sbase = e * N * (K // 32) + rn * (K // 32)
    xb = x_ptr + slot * K
    # one iteration covers NW int32 words = 8*NW nibbles = 8*NW k values,
    # which is 8*NW/32 scale groups; keep NW a multiple of 32 so each word falls
    # inside one scale group (32 k = 16 bytes = 4 words)
    NG: tl.constexpr = NW // 4
    for k0 in range(0, K // 8, NW):
        w = tl.load(p32_ptr + pbase[:, None] + (k0 + tl.arange(0, NW))[None, :])
        sg = tl.load(s_ptr + sbase[:, None] + (k0 // 4 + tl.arange(0, NG))[None, :]).to(tl.int32)
        grp = tl.zeros((BM, NG), dtype=tl.float32)
        for jj in tl.static_range(4):                      # 4 words per scale group
            byte_lo = (w >> (8 * (2 * jj))) & 0xFF
            byte_hi = (w >> (8 * (2 * jj) + 8)) & 0xFF
            ki = 8 * (k0 + tl.arange(0, NW)) + 2 * jj
            xe0 = tl.load(xb + ki).to(tl.float32)
            xo0 = tl.load(xb + ki + 1).to(tl.float32)
            xe1 = tl.load(xb + ki + 8).to(tl.float32)
            xo1 = tl.load(xb + ki + 9).to(tl.float32)
            v0 = _deq(byte_lo & 0xF).to(tl.float32) * xe0 + _deq((byte_lo >> 4) & 0xF).to(tl.float32) * xo0
            v1_ = _deq(byte_hi & 0xF).to(tl.float32) * xe1 + _deq((byte_hi >> 4) & 0xF).to(tl.float32) * xo1
            grp += tl.reshape(v0 + v1_, (BM, NG, 2)).sum(axis=2)
        mul = tl.exp2((sg - 127).to(tl.float32))           # one multiply per 32 k
        acc += tl.sum(grp * mul, axis=1)
    tl.store(o_ptr + slot * N + rn, acc.to(tl.bfloat16))


def gemv_vD(packed, scales, x, eidx, N, K, BM=16, NW=32, warps=4):
    o = torch.empty((x.shape[0], N), dtype=torch.bfloat16, device=packed.device)
    _gemv_vD[(x.shape[0], triton.cdiv(N, BM))](
        packed.view(torch.int32), scales, x, eidx, o, K, N, BM, NW, num_warps=warps)
    return o


def wall(fn, iters=30):
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main():
    dev = torch.device("musa", 0)
    torch.musa.set_device(0)
    g = torch.Generator(device="cpu").manual_seed(0)
    H, I, S, P = 5120, 2304, 16, 6
    N1, K1, N2, K2 = 2 * I, H, H, I
    w13 = torch.randint(0, 256, (S, N1, K1 // 2), generator=g, dtype=torch.uint8).to(dev)
    w2 = torch.randint(0, 256, (S, N2, K2 // 2), generator=g, dtype=torch.uint8).to(dev)
    s13 = torch.full((S, N1, K1 // 32), 127, dtype=torch.uint8, device=dev)
    s2 = torch.full((S, N2, K2 // 32), 127, dtype=torch.uint8, device=dev)
    x = torch.randn(P, H, generator=g).bfloat16().to(dev)
    eidx = torch.arange(P, device=dev, dtype=torch.int64)
    mb = P * (N1 * K1 // 2 + N2 * K2 // 2) / 1e6
    print(f"variant D (scale hoisted to the 32-group, one reduce per group); {mb:.0f} MB, P={P}")
    print(f"{'BM':>4}{'NW':>5}{'w':>3}{'us':>9}{'GB/s':>7}")
    best = None
    for BM in (16, 32):
        for NW in (32, 64):
            for warps in (4, 8):
                try:
                    a = wall(lambda: gemv_vD(w13.view(S * N1, K1 // 2), s13.view(S * N1, K1 // 32),
                                             x, eidx, N1, K1, BM, NW, warps))
                    b = wall(lambda: gemv_vD(w2.view(S * N2, K2 // 2), s2.view(S * N2, K2 // 32),
                                             x, eidx, N2, K2, BM, NW, warps))
                except Exception as exc:
                    print(f"{BM:>4}{NW:>5}{warps:>3}  ERR {type(exc).__name__}: {str(exc)[:50]}")
                    continue
                tot = a + b
                print(f"{BM:>4}{NW:>5}{warps:>3}{tot:>9.1f}{mb / tot * 1e3:>7.0f}", flush=True)
                if best is None or tot < best[0]:
                    best = (tot, BM, NW, warps)
    if best:
        print(f"best D: {best[0]:.1f} us (BM={best[1]} NW={best[2]} w={best[3]}) | "
              f"C 560.9 | v1 603.4 | fp8 421.9 => vs C {560.9 / best[0]:.2f}x, "
              f"vs fp8 {421.9 / best[0]:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
