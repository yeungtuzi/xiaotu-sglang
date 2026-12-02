#!/usr/bin/env python3
"""Find a numerically correct *and* fast TileLang FP8 SIMT GEMV config (bs=1).

The shared-accumulator formulation wrote only part of the output for some tile
shapes, so this scans configs and reports, for each one:

  * rel_err against an fp32 reference (per element, normalised by max|ref|),
  * achieved GB/s over the fp8 weight bytes,
  * how many output rows were actually written (stale-buffer detector: run twice
    with different inputs; rows that do not change were never written).

Only configs with rel_err <= 5e-2 (the fp8 x-quantisation budget) and 100% of rows
updated are considered usable; the fastest such config is the bs=1 candidate.

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/tl_fp8_simt_scan.py
"""

import sys
import time

import torch
import tilelang
import tilelang.language as T

CONFIGS = [
    (64, 64, 128),
    (64, 128, 256),
    (32, 64, 64),
    (128, 64, 128),
    (64, 64, 64),
    (128, 128, 256),
]
N, K = 2048, 1280
HBM_GBS = 1500.0


def build(n: int, k: int, bn: int, bk: int, threads: int):
    ns = bk // 32

    @tilelang.jit(out_idx=[-1])
    def factory():
        @T.prim_func
        def main(
            X: T.Tensor((1, k), "bfloat16"),
            W: T.Tensor((n, k), "float8_e4m3"),
            S: T.Tensor((n // 32, k // 32), "float32"),
            Out: T.Tensor((1, n), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(n, bn), threads=threads) as bx:
                accs = T.alloc_shared((bn, bk), "float32")
                w_s = T.alloc_shared((bn, bk), "float8_e4m3")
                s_s = T.alloc_shared((bn // 32, ns), "float32")
                for i, j in T.Parallel(bn, bk):
                    accs[i, j] = 0.0
                for ko in T.Pipelined(k // bk, num_stages=3):
                    T.copy(W[bx * bn, ko * bk], w_s)
                    T.copy(S[bx * bn // 32, ko * ns], s_s)
                    for i, j in T.Parallel(bn, bk):
                        accs[i, j] += (
                            w_s[i, j].astype("float32")
                            * s_s[i // 32, j // 32]
                            * X[0, ko * bk + j].astype("float32")
                        )
                for i in T.Parallel(bn):
                    _acc = T.alloc_var("float32")
                    _acc = 0.0
                    for j in T.serial(bk):
                        _acc += accs[i, j]
                    Out[0, bx * bn + i] = _acc.astype("bfloat16")

        return main

    return factory()


def wall(fn, iters: int = 50) -> float:
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main() -> int:
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    g = torch.Generator(device="cpu").manual_seed(0)
    w = torch.randn(N, K, generator=g) * 0.02
    wq = w.to(torch.float8_e4m3fn)
    scale = (w.view(N // 32, 32, K // 32, 32).abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-8)
    w64 = wq.float().double() * scale.double().repeat_interleave(32, 0).repeat_interleave(32, 1)
    x1 = (torch.randn(1, K, generator=g) * 0.1).bfloat16()
    x2 = (torch.randn(1, K, generator=g) * 0.1).bfloat16()
    ref = (x1.double() @ w64.t()).float()
    denom = ref.abs().max().item()

    print(f"fp32 reference |out| max = {denom:.3e}; tolerance rel_err <= 5e-2 and 100% rows written")
    print(f"{'BN':>4}{'BK':>4}{'thr':>5}{'us':>8}{'GB/s':>8}{'rel_err':>10}{'rows_written':>14}  verdict")
    best = None
    for bn, bk, threads in CONFIGS:
        try:
            kern = build(N, K, bn, bk, threads)
            o1 = kern(x1.to(dev), wq.to(dev), scale.float().to(dev)).float().cpu()
            o2 = kern(x2.to(dev), wq.to(dev), scale.float().to(dev)).float().cpu()
        except Exception as exc:  # noqa: BLE001
            print(f"{bn:>4}{bk:>4}{threads:>5}    compile/run failed: {type(exc).__name__}: {str(exc)[:60]}")
            continue
        us = wall(lambda: kern(x1.to(dev), wq.to(dev), scale.float().to(dev)))
        gbs = N * K / us / 1e3
        rel = (o1[0] - ref[0]).abs().max().item() / denom
        written = int((o1[0] != o2[0]).sum().item())
        ok = rel <= 5e-2 and written == N and gbs <= HBM_GBS
        print(f"{bn:>4}{bk:>4}{threads:>5}{us:>8.1f}{gbs:>8.0f}{rel:>10.2e}"
              f"{written:>7}/{N:<6}  {'OK' if ok else 'NO'}")
        if ok and (best is None or gbs > best[0]):
            best = (gbs, bn, bk, threads)

    if best:
        print(f"\nbest usable config: BN={best[1]} BK={best[2]} threads={best[3]} -> {best[0]:.0f} GB/s")
        print(f"projection: 752.6 MB/layer bf16-bytes vs 376.3 MB fp8 => "
              f"{752.6 / best[0] * 1e3:.0f} us vs {376.3 / best[0] * 1e3:.0f} us per layer")
        print("ALL PASS")
        return 0
    print("\nno usable config: the SIMT formulation is broken, use the mma backend")
    return 1


if __name__ == "__main__":
    sys.exit(main())
