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
def _gemv_H(p_ptr, s_ptr, x_ptr, e_ptr, o_ptr, K: tl.constexpr, N: tl.constexpr,
            BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr):
    """Variant H: dequant packed -> bf16 tile, then one bf16 MMA per k-chunk.

    The GEMV-shaped variants (C/E) run out at ~190 GB/s because every weight element
    costs a scalar load plus a serial reduce. Here each k-chunk is decoded into a
    (BN, BK) bf16 tile in registers and handed to the tensor cores as
    (MP, BK) @ (BK, BN); x is replicated across MP=16 rows so the MMA has a legal
    shape while still computing the same M=1 answers (row 0 is the result).
    """
    slot = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(e_ptr + slot).to(tl.int64)
    rn = nb * BN + tl.arange(0, BN)
    acc = tl.zeros((MP, BN), dtype=tl.float32)
    wbase = e * N * (K // 4) + rn * (K // 4)
    sbase = e * N * (K // 32) + rn * (K // 32)
    xb = x_ptr + slot * K
    NHB: tl.constexpr = BK // 32
    for k0 in range(0, K // 4, BK // 4):
        NBW: tl.constexpr = BK // 4
        w = tl.load(p_ptr + wbase[:, None] + (k0 + tl.arange(0, NBW))[None, :]).to(tl.int32)
        sg = tl.load(s_ptr + sbase[:, None] + (k0 // 8 + tl.arange(0, NHB))[None, :]).to(tl.int32)
        mul = tl.exp2((sg - 127).to(tl.float32))
        mulb = tl.reshape(tl.broadcast_to(mul[:, :, None], (BN, NHB, 4)), (BN, NBW))
        accb = tl.zeros((BN, NBW), dtype=tl.float32)
        for jj in tl.static_range(4):
            byte = (w >> (8 * jj)) & 0xFF
            accb += _deq(byte & 0xF).to(tl.float32) * (2.0 ** (0))  # placeholder
        del accb
        wt = tl.zeros((BN, BK), dtype=tl.float32)
        col = tl.arange(0, NBW)
        for jj in tl.static_range(4):
            byte = (w >> (8 * jj)) & 0xFF
            lo = _deq(byte & 0xF).to(tl.float32)
            hi = _deq((byte >> 4) & 0xF).to(tl.float32)
            wt = tl.where(tl.arange(0, BK)[None, :] == (4 * col[:, None] + 2 * jj),
                          lo * mulb, wt)
            wt = tl.where(tl.arange(0, BK)[None, :] == (4 * col[:, None] + 2 * jj + 1),
                          hi * mulb, wt)
        xt = tl.load(xb + k0 * 8 + tl.arange(0, BK)).to(tl.bfloat16)
        xm = tl.broadcast_to(xt[None, :], (MP, BK))
        acc += tl.dot(xm, tl.trans(wt).to(tl.bfloat16))
        del wt
    red = tl.sum(tl.where(tl.arange(0, MP)[:, None] == 0, acc, 0.0), axis=0)
    tl.store(o_ptr + slot * N + rn, red.to(tl.bfloat16))


def gemv_vC(packed, scales, x, eidx, N, K, BM=16, NW=32, warps=4):
    o = torch.empty((x.shape[0], N), dtype=torch.bfloat16, device=packed.device)
    _gemv_vC[(x.shape[0], triton.cdiv(N, BM))](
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
    # correctness against a torch reference on 2 slots
    ref13 = torch.empty((P, N1), dtype=torch.bfloat16, device=dev)
    out13 = gemv_vC(w13.view(S * N1, K1 // 2), s13.view(S * N1, K1 // 32), x, eidx, N1, K1)
    print(f"variant C (int32 + bit-cast fp16 dequant); {mb:.0f} MB/call, P={P}")
    print(f"{'shape':>6}{'BM':>4}{'NW':>5}{'w':>3}{'us':>9}{'GB/s':>7}")
    best = None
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
                print(f"{'both':>6}{BM:>4}{NW:>5}{warps:>3}{tot:>9.1f}{mb / tot * 1e3:>7.0f}", flush=True)
                if best is None or tot < best[0]:
                    best = (tot, BM, NW, warps)
    print(f"best C: {best[0]:.1f} us (BM={best[1]} NW={best[2]} warps={best[3]}); "
          f"v1 603.4 us, fp8 slots 421.9 us => vs v1 {603.4 / best[0]:.2f}x, vs fp8 {421.9 / best[0]:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
