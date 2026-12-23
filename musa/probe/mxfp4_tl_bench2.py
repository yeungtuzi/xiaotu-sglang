"""Current-API test+bench for the TileLang MXFP4 GEMV: exact values and time, one run.

Payload is 0x22 everywhere (both nibbles decode to exactly 1.0) and scales differ per
32-element block (2^(b mod 5)), so the expected value is sum_k scale(k)*x[k] - any block
index error shows up immediately. Timing is taken in the same process as the assertion.
"""
import sys
import time

import torch

sys.path.insert(0, "/h/probe")
import mxfp4_gemv_tl as tl4

H, I, S, P = 5120, 2304, 6, 6


def wall(fn, iters=20):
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
    g = torch.Generator(device="cpu").manual_seed(5)
    total_us = 0.0
    total_mb = 0.0
    ok = True
    for name, n, k in (("w13", 2 * I, H), ("w2", H, I)):
        packed = torch.full((S, n, k // 2), 0x22, dtype=torch.uint8)
        su = (torch.arange(k // 32).remainder(5) + 126).to(torch.uint8)
        scales = su[None, None, :].expand(S, n // 32, k // 32).contiguous().to(dev)
        x = torch.randn(P, k, generator=g).to(torch.float16).to(dev)
        pt, s = tl4.prepare(packed.to(dev), scales)
        for bn in (64, 128, 256):
            try:
                out = tl4.mxfp4_gemv_batched(x, pt, s, bn=bn)
                per_k = torch.exp2(su.float() - 127.0).repeat_interleave(32).to(torch.float64).cpu()
                ref = (per_k * x.cpu().float().to(torch.float64)).sum().item()
                got = out.float().cpu()
                err = (got - ref).abs().max().item() / abs(ref)
                us = wall(lambda: tl4.mxfp4_gemv_batched(x, pt, s, bn=bn))
                mb = P * n * k // 2 / 1e6
                tag = "OK" if err < 5e-3 else "FAIL"
                ok = ok and err < 5e-3
                print(f"{name} bn={bn:>3}: {us:8.1f} us  {mb / us * 1e3:5.0f} GB/s  rel_max={err:.2e} {tag}",
                      flush=True)
                if bn == 128:
                    total_us += us
                    total_mb += mb
            except Exception as exc:
                print(f"{name} bn={bn}: ERR {str(exc)[:70]}", flush=True)
    print(f"per-layer(2 shapes) {total_us:.1f} us, {total_mb:.0f} MB, {total_mb / total_us * 1e3:.0f} GB/s"
          f"  [fp8 slot 419 us, target <=280 us]")
    print("ALL PASS" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
