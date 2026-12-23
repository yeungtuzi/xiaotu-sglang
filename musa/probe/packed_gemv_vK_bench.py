"""Variant K: the *known-good* pool kernel with three independent, flag-gated changes.

Baseline (verified rel_L2 1.65e-3, 984 us per 6-pair call):
  int32 payload loads at K//8, uint8 scales + exp2 in the loop, x loaded per byte-lane
  with stride 8 (uncoalesced).

Flags, so that each can be measured alone (the earlier failure mode was bundling three
changes at once and then being unable to attribute anything):
  SF32  scales arrive pre-expanded to float32 (kills exp2, and sidesteps the uint8
        pointer + int64 offset that faulted on MUSA)
  XCOAL x is pre-transposed to (K/8, 8) so the eight nibble lanes are contiguous loads
  BLK   one 32-k block per iteration (MB=4), so the scale is applied once per block
        after the row reduction instead of once per element

Every configuration asserts rel_L2 against a fp32/fp64 torch reference in the same run.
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
def _deq(nib):
    m = nib & 0x7
    h = m >> 1
    pw = tl.where(h == 0, 0.5, tl.where(h == 1, 1.0, tl.where(h == 2, 2.0, 4.0)))
    mag = tl.where(m == 0, 0.0, tl.where(m == 1, 0.5, (1.0 + 0.5 * (m & 1).to(tl.float32)) * pw))
    return tl.where((nib & 0x8) != 0, -mag, mag)


@triton.jit
def _gemv_K(p_ptr, s_ptr, x_ptr, e_ptr, o_ptr, K: tl.constexpr, N: tl.constexpr,
            BM: tl.constexpr, MB: tl.constexpr, SF32: tl.constexpr, XCOAL: tl.constexpr,
            BLK: tl.constexpr):
    slot = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(e_ptr + slot).to(tl.int64)
    rn = nb * BM + tl.arange(0, BM)
    acc = tl.zeros((BM,), dtype=tl.float32)
    pbase = e * N * (K // 8) + rn * (K // 8)
    sbase = e * N * (K // 32) + rn * (K // 32)
    xb = x_ptr + slot * K
    for k0 in range(0, K // 8, MB):
        w = tl.load(p_ptr + pbase[:, None] + (k0 + tl.arange(0, MB))[None, :]).to(tl.int32)
        accw = tl.zeros((BM, MB), dtype=tl.float32)
        for jj in tl.static_range(4):
            byte = (w >> (8 * jj)) & 0xFF
            lo = _deq(byte & 0xF)
            hi = _deq((byte >> 4) & 0xF)
            if XCOAL:
                # x_t layout (P, 8, K/8): lane jj is contiguous along the last axis
                xe = tl.load(xb + (2 * jj) * (K // 8) + k0 + tl.arange(0, MB)).to(tl.float32)
                xo = tl.load(xb + (2 * jj + 1) * (K // 8) + k0 + tl.arange(0, MB)).to(tl.float32)
                accw += lo * xe[None, :] + hi * xo[None, :]
            else:
                xk = 8 * (k0 + tl.arange(0, MB))
                xe = tl.load(xb + xk + 2 * jj).to(tl.float32)
                xo = tl.load(xb + xk + 2 * jj + 1).to(tl.float32)
                accw += lo * xe[None, :] + hi * xo[None, :]
        if SF32:
            mul = tl.load(s_ptr + sbase + (k0 // 4))
        else:
            sg = tl.load(s_ptr + sbase[:, None] + (k0 // 4 + tl.arange(0, 1))[None, :]).to(tl.int32)
            mul = tl.exp2((sg - 127).to(tl.float32))
            mul = tl.sum(mul, axis=1)
        if BLK:
            acc += tl.sum(accw, axis=1) * mul
        else:
            mulw = tl.reshape(tl.broadcast_to(mul[:, None], (BM, MB)), (BM, MB))
            acc += tl.sum(accw * mulw, axis=1)
    tl.store(o_ptr + slot * N + rn, acc.to(tl.bfloat16))


def gemv_K(packed, scales, x, eidx, N, K, BM=16, MB=4, sf32=True, xcoal=True, blk=True,
           warps=4, stages=1):
    if xcoal:
        xin = x.view(x.shape[0], -1, 8).transpose(1, 2).contiguous()
    else:
        xin = x.contiguous()
    o = torch.empty((x.shape[0], N), dtype=torch.bfloat16, device=packed.device)
    _gemv_K[(x.shape[0], triton.cdiv(N, BM))](
        packed.view(torch.int32), scales, xin, eidx, o, K, N, BM, MB, sf32, xcoal, blk,
        num_warps=warps, num_stages=stages)
    return o


def main():
    dev = torch.device("musa", 0)
    torch.musa.set_device(0)
    H, I, S, P = 5120, 2304, 8, 6
    g = torch.Generator(device="cpu").manual_seed(11)
    packed, s_f32, s_u8 = {}, {}, {}
    for name, N, K in (("w13", 2 * I, H), ("w2", H, I)):
        packed[name] = torch.randint(0, 256, (S, N, K // 2), dtype=torch.uint8, generator=g).to(dev)
        su = torch.randint(124, 131, (S, N // 32, K // 32), dtype=torch.uint8, generator=g)
        s_u8[name] = su.to(dev)
        s_f32[name] = torch.exp2(su.float() - 127.0).contiguous().to(dev)
    x = torch.randn(P, H, generator=g).to(torch.bfloat16).to(dev)
    eidx = torch.arange(P, device=dev, dtype=torch.int64)
    vt = _vt(dev)
    vtc = vt.cpu()

    def ref13(xin):
        N, K = 2 * I, H
        out = torch.empty((P, N), dtype=torch.float64)
        for t in range(P):
            p = packed["w13"][t].to(torch.int64).cpu()
            lo = vtc[p & 0xF].to(torch.float64)
            hi = vtc[(p >> 4) & 0xF].to(torch.float64)
            w = torch.empty((N, K), dtype=torch.float64)
            w[:, 0::2] = lo
            w[:, 1::2] = hi
            sc = s_f32["w13"][t].to(torch.float64).cpu().repeat_interleave(32, 0).repeat_interleave(32, 1)
            out[t] = xin[t].float().cpu().to(torch.float64) @ (w * sc).T
        return out.to(torch.float32)

    ref = ref13(x)
    print("ref nan:", int(torch.isnan(ref).sum()), "absmax:", float(ref.abs().max()), flush=True)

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
    print(f"{mb:.0f} MB/call; fp8 slot 419 us, baseline packed 984 us")
    print(f"{'sf32':>5}{'xcoal':>6}{'blk':>4}{'BM':>4}{'MB':>4}{'w':>3}{'us':>9}{'GB/s':>7}  rel_L2")
    best = None
    for sf32 in (False, True):
        for xcoal in (False, True):
            for blk in (False, True):
                for BM in (16, 32):
                    MB = 4 if blk else 8
                    for warps in (4, 8):
                        try:
                            sc = s_f32["w13"] if sf32 else s_u8["w13"]
                            out = gemv_K(packed["w13"], sc, x, eidx, 2 * I, H, BM=BM, MB=MB,
                                         sf32=sf32, xcoal=xcoal, blk=blk, warps=warps)
                            o_cpu = out.float().cpu()
                            if best is None:
                                print("   out nan:", int(torch.isnan(o_cpu).sum()),
                                      "absmax:", float(torch.nan_to_num(o_cpu).abs().max()),
                                      "ref123:", o_cpu[0, :3].tolist(), ref[0, :3].tolist(), flush=True)
                            err = ((torch.nan_to_num(o_cpu) - torch.nan_to_num(ref)).norm()
                                   / ref.norm()).item()

                            def both():
                                a = gemv_K(packed["w13"], sc, x, eidx, 2 * I, H, BM=BM, MB=MB,
                                           sf32=sf32, xcoal=xcoal, blk=blk, warps=warps)
                                b = gemv_K(packed["w2"], s_f32["w2"] if sf32 else s_u8["w2"],
                                           torch.zeros(P, I, dtype=torch.bfloat16, device=dev),
                                           eidx, H, I, BM=BM, MB=MB, sf32=sf32,
                                           xcoal=xcoal, blk=blk, warps=warps)
                                return a, b

                            us = wall(both)
                            tag = "OK" if err < 3e-2 else "FAIL"
                            print(f"{int(sf32):>5}{int(xcoal):>6}{int(blk):>4}{BM:>4}{MB:>4}{warps:>3}"
                                  f"{us:>9.1f}{mb / us * 1e3:>7.0f}  {err:.2e} {tag}", flush=True)
                            if err < 3e-2 and (best is None or us < best[0]):
                                best = (us, sf32, xcoal, blk, BM, MB, warps, err)
                        except Exception as exc:
                            print(f"{int(sf32):>5}{int(xcoal):>6}{int(blk):>4}{BM:>4}{MB:>4}{warps:>3}"
                                  f"  ERR {str(exc)[:50]}", flush=True)
    print("best K:", best)
    return 0 if best else 1


if __name__ == "__main__":
    raise SystemExit(main())
