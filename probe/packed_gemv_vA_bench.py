#!/usr/bin/env python3
"""Variant A: int32 payload loads, unchanged float32 gathers and scale maths.

Single variable versus packed_gemv v1 (`patches/mxfp4_decode_gemv.py`): the payload
is read as int32 (4 bytes per load instruction) instead of 1 byte per load. The
LUT is still a float32 table gathered twice per byte, and the scale multiply is
still per 16-element group, so any delta is attributable to load width alone.
"""
import time
import torch
import triton
import triton.language as tl

_NIB = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_CACHE = {}


def vt(device):
    t = _CACHE.get(str(device))
    if t is None:
        t = torch.tensor(_NIB, dtype=torch.float32, device=device)
        _CACHE[str(device)] = t
    return t


@triton.jit
def _gemv_vA(p32_ptr, s_ptr, vt_ptr, x_ptr, e_ptr, o_ptr,
             K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, NW: tl.constexpr):
    slot = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(e_ptr + slot).to(tl.int64)
    rn = nb * BM + tl.arange(0, BM)
    acc = tl.zeros((BM,), dtype=tl.float32)
    pbase = e * N * (K // 4) + rn * (K // 4)      # int32 view: K/4 per row
    sbase = e * N * (K // 32) + rn * (K // 32)
    xb = x_ptr + slot * K
    NG: tl.constexpr = NW // 4                    # 4 int32 == 32 elements == one scale
    for k0 in range(0, K // 8, NW):               # NW int32 == 8*NW elements
        rb = k0 + tl.arange(0, NW)
        w = tl.load(p32_ptr + pbase[:, None] + rb[None, :])          # (BM, NW) int32
        sg = tl.load(s_ptr + sbase[:, None] + (k0 // 4 + tl.arange(0, NG))[None, :]).to(tl.int32)
        mul_g = tl.exp2((sg - 127).to(tl.float32))
        mul = tl.reshape(tl.broadcast_to(mul_g[:, :, None], (BM, NG, 4)), (BM, NW))
        for jj in tl.static_range(4):
            byte = (w >> (8 * jj)) & 0xFF
            lo = tl.load(vt_ptr + (byte & 0xF)) * mul
            hi = tl.load(vt_ptr + ((byte >> 4) & 0xF)) * mul
            # byte jj of int32 i covers elements 8*i + 2*jj and +1
            ki = 8 * (k0 + tl.arange(0, NW)) + 2 * jj
            xe = tl.load(xb + ki).to(tl.float32)
            xo = tl.load(xb + ki + 1).to(tl.float32)
            acc += tl.sum(lo * xe[None, :] + hi * xo[None, :], axis=1)
    tl.store(o_ptr + slot * N + rn, acc.to(tl.bfloat16))


def gemv_vA(packed, scales, x_slots, eidx, N, K, BM=16, NW=32, warps=4):
    o = torch.empty((x_slots.shape[0], N), dtype=torch.bfloat16, device=packed.device)
    p32 = packed.view(torch.int32)
    _gemv_vA[(x_slots.shape[0], triton.cdiv(N, BM))](
        p32, scales, vt(packed.device), x_slots, eidx, o, K, N, BM, NW, num_warps=warps)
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
    N1, K1 = 2 * I, H
    N2, K2 = H, I
    w13 = torch.randint(0, 256, (S, N1, K1 // 2), generator=g, dtype=torch.uint8).to(dev)
    w2 = torch.randint(0, 256, (S, N2, K2 // 2), generator=g, dtype=torch.uint8).to(dev)
    s13 = torch.full((S, N1, K1 // 32), 127, dtype=torch.uint8, device=dev)
    s2 = torch.full((S, N2, K2 // 32), 127, dtype=torch.uint8, device=dev)
    x = torch.randn(P, H, generator=g).bfloat16().to(dev)
    eidx = torch.arange(P, device=dev, dtype=torch.int64)
    mb = P * (N1 * K1 // 2 + N2 * K2 // 2) / 1e6
    print(f"variant A (int32 loads only); packed {mb:.0f} MB/call, P={P}")
    print(f"{'shape':>6}{'BM':>4}{'NW':>5}{'w':>3}{'us':>9}{'GB/s':>7}")
    best = None
    for BM in (16, 32):
        for NW in (16, 32, 64):
            for warps in (4, 8):
                try:
                    us13 = wall(lambda: gemv_vA(w13.view(S * N1, K1 // 2), s13.view(S * N1, K1 // 32),
                                                x, eidx, N1, K1, BM, NW, warps))
                    us2 = wall(lambda: gemv_vA(w2.view(S * N2, K2 // 2), s2.view(S * N2, K2 // 32),
                                               x, eidx, N2, K2, BM, NW, warps))
                except Exception as e:
                    print(f"  BM={BM} NW={NW} w={warps}  ERR {type(e).__name__}: {str(e)[:50]}")
                    continue
                tot = us13 + us2
                print(f"{'both':>6}{BM:>4}{NW:>5}{warps:>3}{tot:>9.1f}{mb / tot * 1e3:>7.0f}", flush=True)
                if best is None or tot < best[0]:
                    best = (tot, BM, NW, warps)
    print(f"best A: {best[0]:.1f} us (BM={best[1]} NW={best[2]} warps={best[3]}) "
          f"vs v1 603.4 us => {603.4 / best[0]:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
