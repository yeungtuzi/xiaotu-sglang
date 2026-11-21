#!/usr/bin/env python3
"""MUSA 链路带宽全景：H2D / D2H / P2P 单向 / P2P 双向并发 / 多流。

目的：判断 35 GB/s 的跨卡 copy 是**链路极限**还是 **torch 的 copy 路径限制**。
（用户实测 PCIe5 x16 的 H2D ≈ 50 GB/s，若 P2P 只有 35 GB/s 就不对劲。）
"""
import time

import torch


def bench(fn, nbytes, iters=20):
    for _ in range(5):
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
    torch.musa.set_device(0)
    print(f"peer(0,1)={torch.musa.can_device_access_peer(0, 1)}", flush=True)

    MB = 84  # 84 MB：足以到平台期，又不至于爆显存
    n = int(MB * 1e6) // 4

    # ---- 1) H2D / D2H（pin 内存）----
    host = torch.empty(n, dtype=torch.float32, pin_memory=True)
    g0 = torch.empty(n, dtype=torch.float32, device="musa:0")
    nb = n * 4
    ms, bw = bench(lambda: g0.copy_(host, non_blocking=False), nb)
    print(f"H2D  : {nb/1e6:6.1f} MB  {ms:7.3f} ms  {bw:6.1f} GB/s", flush=True)
    ms, bw = bench(lambda: host.copy_(g0, non_blocking=False), nb)
    print(f"D2H  : {nb/1e6:6.1f} MB  {ms:7.3f} ms  {bw:6.1f} GB/s", flush=True)

    # ---- 2) P2P 单向 ----
    s0 = torch.ones(n, dtype=torch.float32, device="musa:0")
    d1 = torch.empty(n, dtype=torch.float32, device="musa:1")
    ms, bw = bench(lambda: d1.copy_(s0, non_blocking=True), nb)
    print(f"P2P 0->1 单向 : {ms:7.3f} ms  {bw:6.1f} GB/s", flush=True)

    # ---- 3) P2P 双向并发（PCIe 全双工）----
    s1 = torch.ones(n, dtype=torch.float32, device="musa:1")
    d0 = torch.empty(n, dtype=torch.float32, device="musa:0")
    st0, st1 = torch.musa.Stream(device="musa:0"), torch.musa.Stream(device="musa:1")

    def both():
        with torch.musa.stream(st0):
            d0.copy_(s1, non_blocking=True)
        with torch.musa.stream(st1):
            d1.copy_(s0, non_blocking=True)
        st0.synchronize()
        st1.synchronize()

    ms, bw = bench(both, nb * 2)
    print(f"P2P 双向并发   : {ms:7.3f} ms  聚合 {bw:6.1f} GB/s（单向约 {bw/2:5.1f}）", flush=True)

    # ---- 4) P2P 分块多流（4 块 × 2 流，掩盖发射/延迟）----
    CH, NS = 4, 2
    chunks = [
        (
            torch.empty(n // CH, dtype=torch.float32, device="musa:1"),
            torch.ones(n // CH, dtype=torch.float32, device="musa:0"),
        )
        for _ in range(CH)
    ]
    streams = [torch.musa.Stream(device="musa:1") for _ in range(NS)]

    def multi():
        for i, (dst, src) in enumerate(chunks):
            with torch.musa.stream(streams[i % NS]):
                dst.copy_(src, non_blocking=True)
        for s in streams:
            s.synchronize()

    ms, bw = bench(multi, nb)
    print(f"P2P {CH}块/{NS}流   : {ms:7.3f} ms  {bw:6.1f} GB/s", flush=True)


if __name__ == "__main__":
    main()
