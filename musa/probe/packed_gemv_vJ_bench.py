"""Variant J: int32 payload loads, coalesced x, one reduction per 32-k block, LUT decode.

Why each change, and what it replaces:
  * payload is read as int32 (8 nibbles per load) instead of byte-wise - 8x fewer loads;
  * x is pre-transposed to (K/8, 8) so the eight nibble lanes need eight *contiguous*
    MB-long loads instead of eight stride-8 gathers (a stride-8 gather wastes 7/8 of every
    cache line, which is why the old kernel could not exceed ~110 GB/s);
  * the scale is applied once per 32-k block on the already-reduced row sum, because an
    MXFP4 block is exactly 32 elements, so MB is fixed at 4 words;
  * the nibble is decoded with a 16-entry LUT gather (option deq=0) or pure arithmetic
    (deq=1) so the two can be compared in one run.

Numerics are asserted in the same run as the timing (rel_L2 < 3e-2 against a fp32 torch
reference built from the same packed bytes), because earlier variants were only ever timed
and two of them were wrong.
"""
import sys, time
import torch, triton
import triton.language as tl

_NIB = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_VT_CACHE = {}


def _vt(device):
    k = str(device)
    if k not in _VT_CACHE:
        _VT_CACHE[k] = torch.tensor(_NIB, dtype=torch.float32, device=device)
    return _VT_CACHE[k]


@triton.jit
def _deq_arith(nib):
    m = nib & 0x7
    h = m >> 1
    pw = tl.where(h == 0, 0.5, tl.where(h == 1, 1.0, tl.where(h == 2, 2.0, 4.0)))
    mag = tl.where(m == 0, 0.0, tl.where(m == 1, 0.5, (1.0 + 0.5 * (m & 1).to(tl.float32)) * pw))
    return tl.where((nib & 0x8) != 0, -mag, mag)


@triton.jit
def _gemv_J(p_ptr, s_ptr, vt_ptr, x_ptr, e_ptr, o_ptr,
            K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, MB: tl.constexpr,
            DEQ: tl.constexpr):
    slot = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(e_ptr + slot).to(tl.int64)
    rn = nb * BM + tl.arange(0, BM)
    acc = tl.zeros((BM,), dtype=tl.float32)
    pbase = e * N * (K // 8) + rn * (K // 8)
    sbase = e * N * (K // 32) + rn * (K // 32)
    # x_t[slot, jj, k8]: the eight nibble lanes of word k8 are x_t[.., jj, k8], all
    # contiguous along k8, so each load below is coalesced.
    xb = x_ptr + slot * (8 * (K // 8))
    for k0 in range(0, K // 8, MB):
        w = tl.load(p_ptr + pbase[:, None] + (k0 + tl.arange(0, MB))[None, :]).to(tl.int32)
        # scales arrive pre-expanded to float32: a uint8 scale pointer indexed with a
        # large int64 offset (expert * N * K/32) faulted on MUSA, and exp2 per element
        # disappears from the loop as a bonus.
        sg = tl.load(s_ptr + sbase + (k0 // 4))
        accw = tl.zeros((BM, MB), dtype=tl.float32)
        for jj in tl.static_range(4):
            byte = (w >> (8 * jj)) & 0xFF
            if DEQ == 0:
                lo = tl.load(vt_ptr + (byte & 0xF))
                hi = tl.load(vt_ptr + ((byte >> 4) & 0xF))
            else:
                lo = _deq_arith(byte & 0xF)
                hi = _deq_arith((byte >> 4) & 0xF)
            # explicit .to(float32): mixing bf16 x with fp32 weights yields NaN on MUSA
            xe = tl.load(xb + (2 * jj) * (K // 8) + k0 + tl.arange(0, MB)).to(tl.float32)
            xo = tl.load(xb + (2 * jj + 1) * (K // 8) + k0 + tl.arange(0, MB)).to(tl.float32)
            accw += lo * xe[None, :] + hi * xo[None, :]
        # MB is fixed at 4 words = 32 k = exactly one MXFP4 block, so one scale applies
        acc += tl.sum(accw, axis=1) * sg                   # (BM,)
    tl.store(o_ptr + slot * N + rn, acc.to(tl.bfloat16))


def gemv_J(packed, scales, xt, eidx, N, K, BM=16, MB=8, deq=0, warps=4, stages=1):
    o = torch.empty((xt.shape[0], N), dtype=torch.bfloat16, device=packed.device)
    _gemv_J[(xt.shape[0], triton.cdiv(N, BM))](
        packed.view(torch.int32), scales, _vt(packed.device), xt, eidx, o,
        K, N, BM, MB, deq, num_warps=warps, num_stages=stages)
    return o


def main():
    dev = torch.device("musa", 0)
    torch.musa.set_device(0)
    H, I, S = 5120, 2304, 8
    P = 6
    g = torch.Generator(device="cpu").manual_seed(7)
    packed, scales = {}, {}
    for name, N, K in (("w13", 2 * I, H), ("w2", H, I)):
        packed[name] = torch.randint(0, 256, (S, N, K // 2), dtype=torch.uint8, generator=g).to(dev)
        s_u8 = torch.randint(124, 131, (S, N // 32, K // 32), dtype=torch.uint8, generator=g)
        scales[name] = torch.exp2(s_u8.float() - 127.0).contiguous().to(dev)
    x = torch.randn(P, H, generator=g).to(torch.bfloat16)
    eidx = torch.arange(P, device=dev, dtype=torch.int64)
    vt = _vt(dev)

    def ref_w13(xin):
        N, K = 2 * I, H
        out = torch.empty((P, N), dtype=torch.float64)
        for t in range(P):
            p = packed["w13"][t].to(torch.int64).cpu()
            lo = vt.cpu()[p & 0xF].to(torch.float64)
            hi = vt.cpu()[(p >> 4) & 0xF].to(torch.float64)
            w = torch.empty((N, K), dtype=torch.float64)
            w[:, 0::2] = lo
            w[:, 1::2] = hi
            sc = scales["w13"][t].to(torch.float64).cpu().repeat_interleave(32, 0).repeat_interleave(32, 1)
            out[t] = xin[t].to(torch.float64) @ (w * sc).T
        return out.to(torch.float32)

    def xt_of(xin):
        # (P, K) -> (P, 8, K/8): lane jj contiguous along the last axis
        return xin.to(dev).to(torch.bfloat16).view(P, -1, 8).transpose(1, 2).contiguous()

    ref13 = ref_w13(x)
    xt13 = xt_of(x)
    # the w2 call uses the w13 output through swiglu, precomputed outside the timer
    gu = ref13.to(dev).to(torch.bfloat16)
    act = (torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]).to(torch.bfloat16)
    xt2 = xt_of(act)

    def wall(fn, iters=20):
        for _ in range(5):
            fn()
        torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.musa.synchronize()
        return (time.perf_counter() - t0) / iters * 1e6

    mb = P * (2 * I * H // 2 + H * I // 2) / 1e6
    print(f"packed bytes per call: {mb:.0f} MB; P={P}; fp8 slot 419 us, old packed 984 us")
    print(f"{'deq':>4}{'BM':>4}{'w':>3}{'st':>3}{'us':>9}{'GB/s':>7}  rel_L2")
    best = None
    for deq in (0, 1):
        for BM in (16, 32, 64):
            for warps in (4, 8):
                for st in (1, 2):
                    try:
                        out = gemv_J(packed["w13"], scales["w13"], xt13, eidx, 2 * I, H,
                                     BM=BM, MB=4, deq=deq, warps=warps, stages=st)
                        err = ((out.float().cpu() - ref13).norm() / ref13.norm()).item()

                        def both():
                            a = gemv_J(packed["w13"], scales["w13"], xt13, eidx, 2 * I, H,
                                       BM=BM, MB=4, deq=deq, warps=warps, stages=st)
                            b = gemv_J(packed["w2"], scales["w2"], xt2, eidx, H, I,
                                       BM=BM, MB=4, deq=deq, warps=warps, stages=st)
                            return a, b

                        us = wall(both)
                        ok = "OK" if err < 3e-2 else "FAIL"
                        print(f"{deq:>4}{BM:>4}{warps:>3}{st:>3}{us:>9.1f}{mb / us * 1e3:>7.0f}  {err:.2e} {ok}", flush=True)
                        if err < 3e-2 and (best is None or us < best[0]):
                            best = (us, deq, BM, warps, st, err)
                    except Exception as exc:
                        print(f"{deq:>4}{BM:>4}{warps:>3}{st:>3}  ERR {str(exc)[:70]}", flush=True)
    print("best J:", best)
    return 0 if best else 1


if __name__ == "__main__":
    raise SystemExit(main())
