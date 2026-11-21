#!/usr/bin/env python3
"""bs=1 解码时 TP all-reduce 的替代方案可行性：5 KB 载荷到底要多久？

背景（本轮 `QFNMX_AR_PROBE` 实测）：decode 的 all-reduce 载荷只有 `[1, 2560] bf16 = 5 KB`，
但每次要走 **0.39–0.76 ms**（裸测 MCCL 5 KB 只要 0.124 ms），并且出现 **46 ms** 的离群值
（这就是"AR 偶尔几十 ms"）。每次 decode 有 96 次 AR ⇒ 约占 decode 时间的一半。

本脚本测三件事（5 KB 量级）：
  1. 一个空 kernel 的发射+执行下限；
  2. peer 写 5 KB（kernel 直接写对端显存）；
  3. "peer 写 + 本地读对端缓冲 + 相加" 的总时间（模拟自制 AR，不含 flag 同步）。
用法：MUSA_VISIBLE_DEVICES=1,2 python3 musa_ar_tiny.py
"""
import ctypes
import time

import torch

LIB = "/usr/local/musa-4.3.5/lib/libmusart.so"


def bench(fn, iters=200, warmup=30):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.musa.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6)  # µs
    ts.sort()
    return ts[0], ts[len(ts) // 2], ts[-1]


def main():
    torch.musa.set_device(0)
    rt = ctypes.CDLL(LIB)
    rt.musaDeviceEnablePeerAccess.restype = ctypes.c_int
    rt.musaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
    print("enable peer:", rt.musaDeviceEnablePeerAccess(1, 0), flush=True)

    import tilelang
    import tilelang.language as T

    N = 1280  # 5 KB：用 fp32 表示（TileLang 的 bf16 逐元素 codegen 在 MUSA 上有编译错误）

    @tilelang.jit(
        execution_backend="cython",
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        },
    )
    def build(n, threads):
        @T.prim_func
        def add3(A: T.Tensor((n,), "float32"), B: T.Tensor((n,), "float32"),
                 C: T.Tensor((n,), "float32")):
            with T.Kernel(1, threads=threads) as bx:
                for i in T.Parallel(n):
                    C[i] = A[i] + B[i]

        return add3

    kern = build(N, 256)
    a0 = torch.ones(N, dtype=torch.float32, device="musa:0")
    b0 = torch.ones(N, dtype=torch.float32, device="musa:0")
    c0 = torch.empty(N, dtype=torch.float32, device="musa:0")
    b1 = torch.ones(N, dtype=torch.float32, device="musa:1")
    c1 = torch.empty(N, dtype=torch.float32, device="musa:1")

    mn, p50, mx = bench(lambda: kern(a0, b0, c0))
    print(f"本地 add3 (5KB)              : min {mn:7.1f} p50 {p50:7.1f} max {mx:8.1f} µs", flush=True)

    # peer store：写到对端显存（c1 在 musa:1）
    def peer_store():
        kern(a0, b0, c1)
    try:
        mn, p50, mx = bench(peer_store)
        print(f"peer store 5KB -> 对端       : min {mn:7.1f} p50 {p50:7.1f} max {mx:8.1f} µs", flush=True)
    except Exception as e:
        print(f"peer store: FAIL {type(e).__name__}: {str(e)[:90]}", flush=True)

    # peer read：从对端读（b1 在 musa:1）
    def peer_read():
        kern(a0, b1, c0)
    try:
        mn, p50, mx = bench(peer_read)
        print(f"peer read 5KB <- 对端        : min {mn:7.1f} p50 {p50:7.1f} max {mx:8.1f} µs", flush=True)
    except Exception as e:
        print(f"peer read: FAIL {type(e).__name__}: {str(e)[:90]}", flush=True)

    # 模拟自制 AR：本地 -> 对端；再从对端读回并相加（两个 kernel，无 flag）
    def ar_like():
        kern(a0, b0, c1)   # 把自己的贡献写到对端
        kern(a0, b1, c0)   # 读对端的贡献并相加（b1 是对方写的）

    try:
        mn, p50, mx = bench(ar_like)
        print(f"2×kernel（模拟自制 AR）      : min {mn:7.1f} p50 {p50:7.1f} max {mx:8.1f} µs", flush=True)
    except Exception as e:
        print(f"ar_like: FAIL {type(e).__name__}: {str(e)[:90]}", flush=True)


if __name__ == "__main__":
    main()
