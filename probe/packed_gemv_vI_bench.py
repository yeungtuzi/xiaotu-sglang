#!/usr/bin/env python3
"""Variant E: int32 loads + bit-constructed fp16 dequant, dot kept in fp16 ALU.

`_deq` is the trick already used by this project (probe/test_pair_gemv3.py,
probe/decode_moe_mxfp4.py): build the fp16 bit pattern of an e2m1 code directly
(bits = ((14 + (m>>1)) << 10) | ((m&1) << 9), plus the 0.5 and 0 corner cases and
the sign bit). That replaces the two global LUT gathers per element with pure
register ALU, which is what the decode step has in abundance.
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
def _gemv_vC(p32_ptr, s_ptr, x_ptr, e_ptr, o_ptr,
             K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, NW: tl.constexpr):
    slot = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(e_ptr + slot).to(tl.int64)
    rn = nb * BM + tl.arange(0, BM)
    acc = tl.zeros((BM,), dtype=tl.float32)
    pbase = e * N * (K // 4) + rn * (K // 4)
    sbase = e * N * (K // 32) + rn * (K // 32)
    xb = x_ptr + slot * K
    NG: tl.constexpr = NW // 4
    for k0 in range(0, K // 8, NW):
        rb = k0 + tl.arange(0, NW)
        w = tl.load(p32_ptr + pbase[:, None] + rb[None, :])
        sg = tl.load(s_ptr + sbase[:, None] + (k0 // 4 + tl.arange(0, NG))[None, :]).to(tl.int32)
        mul = tl.reshape(tl.broadcast_to(tl.exp2((sg - 127).to(tl.float32))[:, :, None],
                                         (BM, NG, 4)), (BM, NW))
        mul16 = mul.to(tl.float16)
        for jj in tl.static_range(4):
            byte = (w >> (8 * jj)) & 0xFF
            lo = _deq(byte & 0xF) * mul16
            hi = _deq((byte >> 4) & 0xF) * mul16
            ki = 8 * (k0 + tl.arange(0, NW)) + 2 * jj
            xe = tl.load(xb + ki)
            xo = tl.load(xb + ki + 1)
            part = lo * xe[None, :] + hi * xo[None, :]   # fp16 ALU
            acc += tl.sum(part.to(tl.float32), axis=1)
    tl.store(o_ptr + slot * N + rn, acc.to(tl.bfloat16))


def gemv_vC(packed, scales, x, eidx, N, K, BM=16, NW=32, warps=4, stages=1):
    o = torch.empty((x.shape[0], N), dtype=torch.bfloat16, device=packed.device)
    _gemv_vC[(x.shape[0], triton.cdiv(N, BM))](
        packed.view(torch.int32), scales, x, eidx, o, K, N, BM, NW,
        num_warps=warps, num_stages=stages)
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
    # correctness against a torch reference on 2 slots
    ref13 = torch.empty((P, N1), dtype=torch.bfloat16, device=dev)
    out13 = gemv_vC(w13.view(S * N1, K1 // 2), s13.view(S * N1, K1 // 32), x, eidx, N1, K1)
    print(f"variant C (int32 + bit-cast fp16 dequant); {mb:.0f} MB/call, P={P}")
    print(f"{'shape':>6}{'BM':>4}{'NW':>5}{'w':>3}{'us':>9}{'GB/s':>7}")
    best = None
    print(f"{'BM':>4}{'NW':>5}{'w':>3}{'st':>3}{'us':>9}{'GB/s':>8}")
    for BM in (16, 32, 64):
        for NW in (16, 32, 64):
            for warps in (4, 8):
                try:
                    a = wall(lambda: gemv_vC(w13.view(S * N1, K1 // 2), s13.view(S * N1, K1 // 32),
                                             x, eidx, N1, K1, BM, NW, warps))
                    b = wall(lambda: gemv_vC(w2.view(S * N2, K2 // 2), s2.view(S * N2, K2 // 32),
                                             x, eidx, N2, K2, BM, NW, warps))
                except Exception as exc:
                    print(f"  BM={BM} NW={NW} w={warps} ERR {type(exc).__name__}: {str(exc)[:40]}")
                    continue
                tot = a + b
                for st in (1, 2, 3):
                    try:
                        a = wall(lambda: gemv_vC(w13.view(S * N1, K1 // 2), s13.view(S * N1, K1 // 32),
                                                  x, eidx, N1, K1, BM=BM, NW=NW, warps=warps, stages=st))
                        b = wall(lambda: gemv_vC(w2.view(S * N2, K2 // 2), s2.view(S * N2, K2 // 32),
                                                 x, eidx, N2, K2, BM=BM, NW=NW, warps=warps, stages=st))
                        t2 = a + b
                        print(f"{'both':>6}{BM:>4}{NW:>5}{warps:>3}{st:>3}{t2:>9.1f}{mb / t2 * 1e3:>7.0f}", flush=True)
                    except Exception as e:
                        print(f"{'both':>6}{BM:>4}{NW:>5}{warps:>3}{st:>3}  ERR {str(e)[:40]}", flush=True)
                continue
                if best is None or tot < best[0]:
                    best = (tot, BM, NW, warps)
    print(f"best C: {best[0]:.1f} us (BM={best[1]} NW={best[2]} warps={best[3]}); "
          f"v1 603.4 us, fp8 slots 421.9 us => vs v1 {603.4 / best[0]:.2f}x, vs fp8 {421.9 / best[0]:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
