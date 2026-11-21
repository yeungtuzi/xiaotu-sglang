#!/usr/bin/env python3
"""用 TileLang kernel 直接读写**对端显存**（绕过 torch 的 copy 路径），测 MTLink 裸带宽。

背景：
  * `mthreads-gmi topo -m` 的 Legend：`MTx = bonded set of x MTLinks` ⇒ 本机 GPUs 之间是 MT2；
  * 但 MCCL 的 LL128 系全废（不搬数据）、SIMPLE 只有 15–22 GB/s、torch `copy_` 只有 34.5 GB/s；
  * 所以想吃到 MTLink 带宽，只能自己发 kernel 走 peer 访问（UVA + peer access 已开）。

障碍：TileLang 默认的 tvm_ffi 适配器会校验 `device_id`：
  `kernel main input Dst device_id expected 0, but got 1`
本脚本试不同 `execution_backend` 来绕过该校验。

用法：MUSA_VISIBLE_DEVICES=1,2 python3 musa_peer_kernel.py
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

    N = 21 * 1024 * 1024 // 4
    BLK = 4096

    def build(backend):
        @tilelang.jit(
            execution_backend=backend,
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

        return k(N, BLK, 256)

    src0 = torch.ones(N, dtype=torch.float32, device="musa:0")
    dst0 = torch.empty(N, dtype=torch.float32, device="musa:0")
    src1 = torch.ones(N, dtype=torch.float32, device="musa:1")
    dst1 = torch.empty(N, dtype=torch.float32, device="musa:1")
    nb = N * 4

    for backend in (None, "cython", "torch_cpp", "dlpack"):
        try:
            kern = build(backend)
        except Exception as e:
            print(f"backend={backend}: build FAIL {type(e).__name__}: {str(e)[:100]}", flush=True)
            continue
        for name, a, b in (
            ("  本地 0->0", src0, dst0),
            ("  peer store 0->1", src0, dst1),
            ("  peer load 1->0", src1, dst0),
        ):
            try:
                ms, bw = bench(lambda a=a, b=b: kern(a, b), nb)
                print(f"backend={backend}{name}: {ms:7.3f} ms  {bw:6.1f} GB/s", flush=True)
            except Exception as e:
                print(f"backend={backend}{name}: FAIL {type(e).__name__}: {str(e)[:90]}", flush=True)


if __name__ == "__main__":
    main()
