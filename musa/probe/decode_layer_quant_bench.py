#!/usr/bin/env python3
"""Decode-layer GEMV: bf16 vs FP8 vs (estimated) MXFP4, on real layer shapes.

Background (user 2026-12-01): prefill's biggest win came from *replacing* a slow
FP8 Triton path with bf16 + vendor ``F.linear`` (``1,809 ms -> 158 ms``,
``dev-docs/DS41F_PREFILL_RESULT_V2.md`` §27). So "FP8 halves the bytes" is not a
result by itself - the kernel has to actually reach bandwidth. This bench measures
each format on the decode shapes and refuses to extrapolate past HBM peak.

Formats and bytes per element:
  bf16   2 B   torch.mm (vendor BLAS)
  fp8    1 B   Triton block-32 GEMV (probe/fp8_gemv_v2.py, scale hoisted)
  mxfp4  0.5 B not implemented yet -> estimated from the measured FP8 GB/s

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/decode_layer_quant_bench.py
"""

from __future__ import annotations

import pathlib
import statistics
import sys

import torch
import triton

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from fp8_gemv_v2 import _gemv_v2_kernel, make_weights  # noqa: E402

H, I = 5120, 2304
DENSE = [("wq_a", 1280, H), ("wq_b", 32768, 1280), ("wkv", 512, H),
         ("wo_a", 8192, 4096), ("wo_b", H, 8192)]
GATE = ("gate", 384, H)
SHARED = [("sh_w1", I, H), ("sh_w3", I, H), ("sh_w2", H, I)]
HBM_GBS = 1750.0  # measured best-case read (see probe/bw_premise.py + wq_b/wo_a below)
LAYERS = 40


def time_wall(fn, iters: int = 100) -> float:
    for _ in range(10):
        fn()
    torch.musa.synchronize()
    t0 = None
    import time

    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main() -> int:
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)

    rows = []
    totals = {"bf16": 0.0, "fp8": 0.0, "mxfp4_est": 0.0}
    bytes_bf16 = bytes_fp8 = 0

    def run(name, n, k, reps=1):
        nonlocal bytes_bf16, bytes_fp8
        wq, ws, wb = make_weights(n, k, dev)
        x = torch.randn(1, k, device=dev, dtype=torch.bfloat16) * 0.1
        out = torch.empty((1, n), dtype=torch.bfloat16, device=dev)

        bf16_us = time_wall(lambda: torch.mm(x, wb.t()))

        def call_fp8(BN=64, BK=128):
            _gemv_v2_kernel[(triton.cdiv(n, BN),)](
                x, wq, ws, out,
                1, n, k,
                x.stride(0), wq.stride(0), ws.stride(0),
                BN=BN, BK=BK,
            )

        fp8_us = time_wall(call_fp8)

        nb = n * k
        bytes_bf16 += nb * 2 * reps
        bytes_fp8 += nb * 1 * reps
        gbs = nb * 2 / bf16_us / 1e3  # bytes / us -> GB/s
        gbs8 = nb * 1 / fp8_us / 1e3
        rows.append((name, n, k, bf16_us, fp8_us, gbs, gbs8))
        totals["bf16"] += bf16_us * reps
        totals["fp8"] += fp8_us * reps
        # MXFP4 estimate: same achieved GB/s as the FP8 kernel, half the bytes
        totals["mxfp4_est"] += fp8_us * 0.5 * reps
        return gbs8

    print(f"{'shape':<8}{'n':>7}{'k':>6}{'bf16_us':>10}{'fp8_us':>10}{'x':>6}"
          f"{'bf16 GB/s':>11}{'fp8 GB/s':>10}")
    for name, n, k in DENSE + SHARED:
        run(name, n, k)
    for name, n, k in DENSE + SHARED:
        pass
    for name, n, k in [GATE]:
        run(name, n, k)
    for r in rows:
        print(f"{r[0]:<8}{r[1]:>7}{r[2]:>6}{r[3]:>10.1f}{r[4]:>10.1f}"
              f"{r[3] / r[4]:>6.2f}{r[5]:>11.0f}{r[6]:>10.0f}")

    print("\n(6 routed experts reuse the shared expert shapes; scale by 6)")
    for key in ("bf16", "fp8"):
        totals[key] += totals[key] * 0  # placeholder for clarity
    per_layer = {
        "bf16": totals["bf16"] + 6 * sum(r[3] for r in rows if r[0].startswith("sh_")),
        "fp8": totals["fp8"] + 6 * sum(r[4] for r in rows if r[0].startswith("sh_")),
    }
    per_layer["mxfp4_est"] = per_layer["fp8"] * 0.5

    print(f"\n{'format':<12}{'us/layer':>10}{'ms/step':>10}{'tok/s':>9}{'GB/s':>9}{'vs bf16':>9}")
    base = per_layer["bf16"]
    for fmt, us in per_layer.items():
        step = us * LAYERS / 1000
        bpe = 2 if fmt == "bf16" else (0.5 if fmt == "mxfp4_est" else 1)
        gbs = bytes_bf16 / 2 * bpe / us / 1e3
        print(f"{fmt:<12}{us:>10.1f}{step:>10.1f}{1000 / step:>9.1f}{gbs:>9.0f}{base / us:>9.2f}x")

    expert_bytes = sum(n * k for _, n, k in SHARED)
    layer_bytes_bf16 = (sum(n * k for _, n, k in DENSE) + GATE[1] * GATE[2]
                        + expert_bytes) * 2 + 6 * expert_bytes * 2
    print(f"\nbytes/layer: bf16 {layer_bytes_bf16 / 1e6:.1f} MB "
          f"(dense+shared+6 experts); fp8 {layer_bytes_bf16 / 2e6:.1f} MB; mxfp4 {layer_bytes_bf16 / 4e6:.1f} MB")
    for fmt, us in per_layer.items():
        bpe = 2 if fmt == "bf16" else (0.5 if fmt == "mxfp4_est" else 1)
        print(f"  {fmt:<10} {layer_bytes_bf16 / 2 * bpe / us / 1e3:6.0f} GB/s effective @ {us:.0f} us/layer")
    peak_ok = all(r[5] <= HBM_GBS * 1.05 and r[6] <= HBM_GBS * 1.05 for r in rows)
    print(f"\n[self-check] all measured GB/s <= {HBM_GBS:.0f} GB/s peak: {peak_ok}")
    print("ALL PASS" if peak_ok else "1 FAILED (implausible bandwidth)")
    return 0 if peak_ok else 1


if __name__ == "__main__":
    sys.exit(main())
