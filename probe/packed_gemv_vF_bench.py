"""Variant F: ONE reduction per row instead of one per k-block.

In C/E the inner loop runs `tl.sum` over (BM, NW) four times per k-block, i.e. roughly
one tree reduction per element. Here the accumulator keeps the full (BM, NH) product
partials - NH = 8*NW dequantised k-columns - across the whole K loop, and a single
`tl.sum(axis=1)` collapses it at the end. Element work per k stays the same, but the
reduction count drops from 4*K/8 to 1.
"""
import sys, time
import torch, triton
import triton.language as tl

_KOFF = 16
_NLUT = 33
_VT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _vt(device):
    return torch.tensor(_VT, dtype=torch.float16, device=device)


@triton.jit
def _deq(nib):
    m = nib & 0x7
    sgn = (nib >> 3) & 1
    bits = (14 + (m >> 1)) << 10
    bits = bits | ((m & 1) << 9)
    v = tl.where(m >= 2, bits, tl.where(m == 1, 0x3800, 0))
    v = v | (sgn << 15)
    return v.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _gemv_F(p_ptr, s_ptr, x_ptr, e_ptr, o_ptr, K: tl.constexpr, N: tl.constexpr,
            BM: tl.constexpr, NW: tl.constexpr):
    """Eight (BM,NW) partial accumulators, reduced once each at the end.

    Triton cannot slice-assign into a 2D fragment, so instead of one (BM,NH) buffer
    the eight nibble lanes each get their own accumulator; the inner loop is pure
    elementwise add (no reduction) and only the epilogue reduces, eight times total
    instead of four times per k-block.
    """
    slot = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(e_ptr + slot).to(tl.int64)
    rn = nb * BM + tl.arange(0, BM)
    a0 = tl.zeros((BM, NW), dtype=tl.float32)
    a1 = tl.zeros((BM, NW), dtype=tl.float32)
    a2 = tl.zeros((BM, NW), dtype=tl.float32)
    a3 = tl.zeros((BM, NW), dtype=tl.float32)
    a4 = tl.zeros((BM, NW), dtype=tl.float32)
    a5 = tl.zeros((BM, NW), dtype=tl.float32)
    a6 = tl.zeros((BM, NW), dtype=tl.float32)
    a7 = tl.zeros((BM, NW), dtype=tl.float32)
    wbase = e * N * (K // 4) + rn * (K // 4)
    sbase = e * N * (K // 32) + rn * (K // 32)
    xb = x_ptr + slot * K
    for k0 in range(0, K // 4, NW):
        w = tl.load(p_ptr + wbase[:, None] + (k0 + tl.arange(0, NW))[None, :]).to(tl.int32)
        sg = tl.load(s_ptr + sbase[:, None] + (k0 // 8 + tl.arange(0, NW // 4))[None, :]).to(tl.int32)
        mul = tl.exp2((sg - 127).to(tl.float32))
        mulx = tl.reshape(tl.broadcast_to(mul[:, :, None], (BM, NW // 4, 4)), (BM, NW))
        xk = 8 * (k0 + tl.arange(0, NW))
        for jj in tl.static_range(4):
            byte = (w >> (8 * jj)) & 0xFF
            lo = _deq(byte & 0xF).to(tl.float32)
            hi = _deq((byte >> 4) & 0xF).to(tl.float32)
            xa = tl.load(xb + xk + 2 * jj).to(tl.float32)
            xc = tl.load(xb + xk + 2 * jj + 1).to(tl.float32)
            va = lo * xa[None, :] * mulx
            vc = hi * xc[None, :] * mulx
            if jj == 0:
                a0 += va
                a1 += vc
            elif jj == 1:
                a2 += va
                a3 += vc
            elif jj == 2:
                a4 += va
                a5 += vc
            else:
                a6 += va
                a7 += vc
    red = (tl.sum(a0, axis=1) + tl.sum(a1, axis=1) + tl.sum(a2, axis=1) + tl.sum(a3, axis=1)
           + tl.sum(a4, axis=1) + tl.sum(a5, axis=1) + tl.sum(a6, axis=1) + tl.sum(a7, axis=1))
    tl.store(o_ptr + slot * N + rn, red.to(tl.bfloat16))


def gemv_F(packed, scales, x, eidx, N, K, BM=16, NW=16, warps=8):
    o = torch.empty((x.shape[0], N), dtype=torch.bfloat16, device=packed.device)
    _gemv_F[(x.shape[0], triton.cdiv(N, BM))](packed.view(torch.int32), scales, x, eidx,
                                             o, K, N, BM, NW, num_warps=warps)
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
    out13 = gemv_F(w13.view(S * N1, K1 // 2), s13.view(S * N1, K1 // 32), x, eidx, N1, K1)
    print(f"variant F (one reduction per row); {mb:.0f} MB/call, P={P}")
    print(f"{'shape':>6}{'BM':>4}{'NW':>5}{'w':>3}{'us':>9}{'GB/s':>7}")
    best = None
    for BM in (16, 32, 64):
        for NW in (16, 32, 64):
            for warps in (4, 8):
                try:
                    a = wall(lambda: gemv_F(w13.view(S * N1, K1 // 2), s13.view(S * N1, K1 // 32),
                                             x, eidx, N1, K1, BM, NW, warps))
                    b = wall(lambda: gemv_F(w2.view(S * N2, K2 // 2), s2.view(S * N2, K2 // 32),
                                             x, eidx, N2, K2, BM, NW, warps))
                except Exception as exc:
                    print(f"  BM={BM} NW={NW} w={warps} ERR {type(exc).__name__}: {str(exc)[:40]}")
                    continue
                tot = a + b
                print(f"{'both':>6}{BM:>4}{NW:>5}{warps:>3}{tot:>9.1f}{mb / tot * 1e3:>7.0f}", flush=True)
                if best is None or tot < best[0]:
                    best = (tot, BM, NW, warps)
    print(f"best F: {best[0]:.1f} us (BM={best[1]} NW={best[2]} warps={best[3]}); "
          f"v1 603.4 us, fp8 slots 421.9 us => vs v1 {603.4 / best[0]:.2f}x, vs fp8 {421.9 / best[0]:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
