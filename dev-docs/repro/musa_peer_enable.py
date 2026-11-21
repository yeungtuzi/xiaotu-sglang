#!/usr/bin/env python3
"""用 ctypes 调 `musaDeviceEnablePeerAccess(peer, flags)`，对比不同 peer 寻址模式的带宽。

背景（`/usr/local/musa-4.3.5/include/driver_types.h`）：
    musaPeerAccessDefault                0x00
    musaPeerAccessUnidirInterleaved      0x01  (e.g. mtlink/pcie ratio 9:55)
    musaPeerAccessBidirInterleaved       0x02  (e.g. mtlink/pcie ratio 1:3)
    musaPeerAccessHeteroInterleaved      0x03
    musaPeerAccessHeteroBidirInterleaved 0x04
⇒ 默认 peer 寻址可能只走 PCIe，要靠 flags 才能用上 MTLink。

用法：MUSA_VISIBLE_DEVICES=1,2 python3 musa_peer_enable.py --flags 0x02
"""
import argparse
import ctypes
import time

import torch

LIB = "/usr/local/musa-4.3.5/lib/libmusart.so"


def bench(fn, nbytes, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.musa.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    ms = sorted(ts)[len(ts) // 2]
    return ms, (nbytes / 1e9) / (ms / 1e3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flags", type=lambda x: int(x, 0), default=0)
    a = ap.parse_args()
    torch.musa.set_device(0)

    rt = ctypes.CDLL(LIB)
    rt.musaDeviceEnablePeerAccess.restype = ctypes.c_int
    rt.musaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
    rc = rt.musaDeviceEnablePeerAccess(1, ctypes.c_uint(a.flags))
    print(f"musaDeviceEnablePeerAccess(1, 0x{a.flags:02x}) -> rc={rc}", flush=True)

    N = 21 * 1024 * 1024 // 4
    nbytes = N * 4
    s0 = torch.ones(N, dtype=torch.float32, device="musa:0")
    d0 = torch.empty(N, dtype=torch.float32, device="musa:0")
    s1 = torch.ones(N, dtype=torch.float32, device="musa:1")
    d1 = torch.empty(N, dtype=torch.float32, device="musa:1")

    ms, bw = bench(lambda: d1.copy_(s0, non_blocking=True), nbytes)
    print(f"  copy_ 0->1 : {ms:7.3f} ms  {bw:6.1f} GB/s", flush=True)

    # peer kernel（cython 后端绕过 device_id 校验）
    import tilelang
    import tilelang.language as T

    @tilelang.jit(
        execution_backend="cython",
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        },
    )
    def k(n, blk, threads):
        @T.prim_func
        def main(Src: T.Tensor((n,), "float32"), Dst: T.Tensor((n,), "float32")):
            with T.Kernel(n // blk, threads=threads) as bx:
                for i in T.Parallel(blk):
                    Dst[bx * blk + i] = Src[bx * blk + i]

        return main

    kern = k(N, 4096, 256)
    for name, src, dst in (
        ("kernel 本地 0->0 ", s0, d0),
        ("kernel peer 0->1 ", s0, d1),
        ("kernel peer 1->0 ", s1, d0),
    ):
        try:
            ms, bw = bench(lambda s=src, d=dst: kern(s, d), nbytes)
            print(f"  {name}: {ms:7.3f} ms  {bw:6.1f} GB/s", flush=True)
        except Exception as e:
            print(f"  {name}: FAIL {type(e).__name__}: {str(e)[:90]}", flush=True)


if __name__ == "__main__":
    main()
