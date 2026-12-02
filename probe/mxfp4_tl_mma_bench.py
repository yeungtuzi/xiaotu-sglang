"""Timing for the MMA TileLang MXFP4 GEMV vs the fp8 slot path (GPU2, no service)."""
import sys
import time
import torch

sys.path.insert(0, "/h/probe")
import mxfp4_gemv_tl as tl4

H, I, S = 5120, 2304, 16
P = 6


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
    shapes = [("w13", 2 * I, H), ("w2", H, I)]
    x = torch.randn(1, H, generator=g).bfloat16().to(dev)
    x2 = torch.randn(1, I, generator=g).bfloat16().to(dev)
    tot = 0.0
    mb = 0.0
    for name, n, k in shapes:
        packed = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8).to(dev)
        scales = torch.full((n // 32, k // 32), 127, dtype=torch.uint8, device=dev)
        xx = x if k == H else x2
        for bn, kb in [(128, 64), (128, 128), (64, 128)]:
            try:
                us = wall(lambda: tl4.mxfp4_gemv_mma(xx, packed, scales, bn=bn, kb=kb, stages=3))
            except Exception as e:
                print(f"{name} n={n} k={k} bn={bn} kb={kb}: ERR {str(e)[:60]}", flush=True)
                continue
            one = P * n * (k // 2) / 1e6
            print(f"{name} n={n} k={k} bn={bn} kb={kb}: {us:7.1f} us/launch, "
                  f"{one:6.1f} MB for {P} experts -> {one / us * 1e3:6.0f} GB/s", flush=True)
            if (bn, kb) == (128, 64):
                tot += us * P
                mb += one
    print(f"per-layer estimate ({P} experts x 2 shapes): {tot:.1f} us, {mb:.0f} MB, "
          f"{mb / tot * 1e3:.0f} GB/s")


if __name__ == "__main__":
    raise SystemExit(main())
