#!/usr/bin/env python3
"""MTLink 裸带宽测试（用 TileLang kernel 直接读写对端显存，绕过 torch 的 copy 路径）。

背景：`mthreads-gmi topo -m` 的 Legend 明确写着
    MTx = Topology path that is a bonded set of x MTLinks
本机 GPUs 之间全是 **MT2 = 2 条 bonded MTLink**，但 torch 的跨卡 `copy_` 只测到
34.5 GB/s（≈PCIe5 x16 的量级）。所以要么 copy 走的是 host 中转/PCIe，
要么 MTLink 没被用上 —— 本脚本用 kernel 直接做 peer store / peer load 来判定。

用法：MUSA_VISIBLE_DEVICES=1,2 python3 musa_mtlink_bw.py
"""
import time

import torch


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
    import tilelang
    import tilelang.language as T

    torch.musa.set_device(0)
    print(f"peer(0,1)={torch.musa.can_device_access_peer(0, 1)}", flush=True)

    N = 21 * 1024 * 1024 // 4          # 21 MB float32
    BLK = 4096

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def build(n, blk, threads):
        @T.prim_func
        def main(Src: T.Tensor((n,), "float32"), Dst: T.Tensor((n,), "float32")):
            with T.Kernel(n // blk, threads=threads) as bx:
                for i in T.Parallel(blk):
                    Dst[bx * blk + i] = Src[bx * blk + i]

        return main

    kern = build(N, BLK, 256)
    nb = N * 4

    src0 = torch.ones(N, dtype=torch.float32, device="musa:0")
    dst0 = torch.empty(N, dtype=torch.float32, device="musa:0")
    src1 = torch.ones(N, dtype=torch.float32, device="musa:1")
    dst1 = torch.empty(N, dtype=torch.float32, device="musa:1")

    for name, a, b, desc in (
        ("本地 0->0（基准）", src0, dst0, "同卡拷贝上限"),
        ("peer store 0->1", src0, dst1, "kernel 写对端显存"),
        ("peer load 1->0", src1, dst0, "kernel 读对端显存"),
    ):
        try:
            ms, bw = bench(lambda a=a, b=b: kern(a, b), nb)
            print(f"{name:20s}: {ms:7.3f} ms  {bw:6.1f} GB/s   ({desc})", flush=True)
        except Exception as e:
            print(f"{name:20s}: FAIL {type(e).__name__}: {str(e)[:120]}", flush=True)


if __name__ == "__main__":
    main()
