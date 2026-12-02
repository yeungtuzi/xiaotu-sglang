"""packed (MXFP4) decode GEMV v2: int32 loads, one int64 gather per byte, scale hoisted.

v1 (patches/mxfp4_decode_gemv.py) measured 603-940 us for 106 MB (113-176 GB/s) because
every element costs a byte-wise load plus two float32 gathers, and the scale multiply is
per element. v2 changes three things and nothing else:

  1. the payload is viewed as int32 -> four bytes per load instruction;
  2. the LUT stores both nibbles of a byte in one int64 (low 32 bits = lo, high = hi), so
     one gather yields both values (0.5 gathers per element instead of 1);
  3. the scale multiply moves out to the accumulator: one multiply per 32 elements.

Run on GPU2, no service:
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/packed_gemv_v2_bench.py
"""
import sys
import time

import torch
import triton
import triton.language as tl

H, I, S = 5120, 2304, 16
NIB = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def make_tab64(device):
    lo = torch.tensor(NIB, dtype=torch.float32)
    rows = []
    for b in range(256):
        l = lo[b & 0xF].view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        h = lo[(b >> 4) & 0xF].view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        rows.append(l | (h << 32))
    return torch.tensor(rows, dtype=torch.int64, device=device)


@triton.jit
def _gemv_v2(p32_ptr, s_ptr, tab_ptr, x_ptr, e_ptr, o_ptr,
             K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr):
    slot = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(e_ptr + slot).to(tl.int64)
    rn = nb * BM + tl.arange(0, BM)
    KW: tl.constexpr = K // 4
    KS: tl.constexpr = K // 32
    acc = tl.zeros((BM,), dtype=tl.float32)
    pbase = e * N * KW + rn * KW
    sbase = e * N * KS + rn * KS
    xb = x_ptr + slot * K
    for g in range(0, KS):
        offs = g * 8 + tl.arange(0, 8)
        w = tl.load(p32_ptr + pbase[:, None] + offs[None, :])            # (BM,8) int32
        s = tl.load(s_ptr + sbase + g).to(tl.float32)
        mul = tl.exp2(s - 127.0)
        sub = tl.zeros((BM,), dtype=tl.float32)
        for j in tl.static_range(4):
            byte = (w >> (8 * j)) & 0xFF
            pair = tl.load(tab_ptr + byte)                                # (BM,8) int64
            lo = (pair & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
            hi = (pair >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
            t = tl.arange(0, 8)
            xe = tl.load(xb + g * 32 + 8 * t + 2 * j).to(tl.float32)
            xo = tl.load(xb + g * 32 + 8 * t + 2 * j + 1).to(tl.float32)
            sub += tl.sum(lo * xe[None, :] + hi * xo[None, :], axis=1)
        acc += sub * mul
    tl.store(o_ptr + slot * N + rn, acc.to(tl.bfloat16))


def run(packed, scales, x, eidx, N, K, BM, warps, tab):
    o = torch.empty((x.shape[0], N), dtype=torch.bfloat16, device=packed.device)
    p32 = packed.view(torch.int32)
    _gemv_v2[(x.shape[0], triton.cdiv(N, BM))](p32, scales, tab, x, eidx, o, K, N, BM,
                                               num_warps=warps)
    return o


def main():
    dev = torch.device("musa", 0)
    torch.musa.set_device(0)
    g = torch.Generator(device="cpu").manual_seed(0)
    shapes = [("w13", 2 * I, H), ("w2", H, I)]
    P = 6
    x = torch.randn(P, H, generator=g).bfloat16().to(dev)
    eidx = torch.arange(P, device=dev, dtype=torch.int64)
    tab = make_tab64(dev)  # outside the timed loop: building it costs ~4 ms
    total_mb = P * sum(N * K // 2 for _, N, K in shapes) / 1e6
    print(f"packed payload per call: {total_mb:.0f} MB, P={P}")
    print(f"{'shape':>5}{'BM':>4}{'warps':>6}{'us':>9}{'GB/s':>8}")
    best = None
    for name, N, K in shapes:
        packed = torch.randint(0, 256, (S, N, K // 2), generator=g, dtype=torch.uint8).to(dev)
        scales = torch.full((S, N, K // 32), 127, dtype=torch.uint8, device=dev)
        for BM in (16, 32, 64):
            for W in (4, 8):
                try:
                    for _ in range(5):
                        run(packed, scales, x, eidx, N, K, BM, W, tab)
                    torch.musa.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(30):
                        run(packed, scales, x, eidx, N, K, BM, W, tab)
                    torch.musa.synchronize()
                    us = (time.perf_counter() - t0) / 30 * 1e6
                except Exception as exc:  # noqa: BLE001
                    print(f"{name:>5}{BM:>4}{W:>6}  ERR {type(exc).__name__}: {str(exc)[:40]}")
                    continue
                print(f"{name:>5}{BM:>4}{W:>6}{us:>9.1f}{N * K // 2 / us * 1e3 / 1e3:>8.0f}"
                      .replace("1e3 / 1e3", ""), flush=True)
                if best is None or us < best[0]:
                    best = (us, name, BM, W)
        del packed, scales
    print("best:", best)


if __name__ == "__main__":
    sys.exit(main())
