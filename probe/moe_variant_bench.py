#!/usr/bin/env python3
"""Benchmark the prebuilt ``xiaotu_moe`` C++ variants at decode batch shapes.

The production server picks ``XIAOTU_MOE_VARIANT`` (default
``avx512_bf16_vbmi_mr4nr4``) at import time, so comparing variants otherwise
costs one 10-minute server restart each. This script builds a single
synthetic engine per variant with the real ds41f shapes
(E=384 experts, H=5120, I=2304, top_k=6) and times ``cpu_prefill`` at the
decode shapes that matter: T=1 (bs=1), T=4 (bs=4) and T=16 (4-seq verify).

Usage (inside ``sgl52run``; keep MUSA_VISIBLE_DEVICES=2 so GPU0 is untouched):
    python3.10 moe_variant_bench.py [--variants all]
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/h/xtu")

H = 5120
I = 2304
E = 384
K = 6
STRIDE = 32

VARIANTS = [
    "avx512_bf16_vbmi_mr4nr4",
    "avx512_bf16_vbmi",
    "avx512_bf16",
    "avx512_bf16_vbmi_pf",
    "avx512_bf16_vbmi_pf4",
    "avx512_bf16_vbmi_pf16",
    "avx512_bf16_vbmi_pf32",
]


def make_arrays():
    w13 = np.full((E, 2 * I, H // 2), 0x22, dtype=np.uint8)
    w2 = np.full((E, H, I // 2), 0x22, dtype=np.uint8)
    s13 = np.full((E, 2 * I, H // STRIDE), 127, dtype=np.uint8)
    s2 = np.full((E, H, I // STRIDE), 127, dtype=np.uint8)
    return w13, w2, s13, s2


def bench_variant(name: str, iters: int = 200, ts=(1, 4, 16)) -> dict:
    import importlib

    import xiaotu_moe.loader as loader
    mod = loader.load(force=name)
    xm_globals = mod
    cfg = xm_globals.MOEConfigV2()
    cfg.num_processes = 1
    cfg.process_id = 0
    cfg.has_gate_proj = True
    cfg.expert_num = E
    cfg.top_k = K
    cfg.hidden_size = H
    cfg.intermediate_size = I
    cfg.max_batch_size = 64
    cfg.max_num_seqs = 256
    cfg.stride = STRIDE
    cfg.group_min_len = 10
    cfg.group_max_len = 4096 + 128
    cfg.groupN = 1
    cfg.groupK = 32
    cfg.activation_type = 0
    cfg.swiglu_limit = 10.0

    w13 = np.full((E, 2 * I, H // 2), 0x22, dtype=np.uint8)
    w2 = np.full((E, H, I // 2), 0x22, dtype=np.uint8)
    s13 = np.full((E, 2 * I, H // STRIDE), 127, dtype=np.uint8)
    s2 = np.full((E, H, I // STRIDE), 127, dtype=np.uint8)
    t0 = time.perf_counter()
    eng = xm_globals.MOE_MXFP4(cfg, w13, w2, s13, s2, 0, 0)
    build_s = time.perf_counter() - t0

    res = {"variant": name, "build_s": build_s}
    for T in ts:
        ids = np.zeros((T, K), dtype=np.int32)
        wts = np.full((T, K), 1.0 / K, dtype=np.float32)
        x = np.random.randn(T, H).astype(np.float16).view(np.uint16)
        out = np.zeros((T, H), dtype=np.float32)
        ids_p, wts_p = ids.ctypes.data, wts.ctypes.data
        x_p, out_p = x.ctypes.data, out.ctypes.data
        for _ in range(5):
            eng.cpu_prefill(T, K, ids_p, wts_p, x_p, out_p)
        t0 = time.perf_counter()
        for _ in range(iters):
            eng.cpu_prefill(T, K, ids_p, wts_p, x_p, out_p)
        res[f"T{T}_us"] = (time.perf_counter() - t0) / iters * 1e6
    del eng, w13, w2, s13, s2
    gc.collect()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument(
        "--ts",
        default="1,4,16",
        help="comma separated token counts; verify widths are bs*(gamma+1)",
    )
    args = ap.parse_args()
    names = args.variants or VARIANTS
    ts = tuple(int(v) for v in args.ts.split(","))
    head = "".join(f"{f'T{t}_us':>9}" for t in ts)
    print(f"{'variant':<26}{'build_s':>9}{head}")
    rows = []
    for name in names:
        try:
            r = bench_variant(name, args.iters, ts)
        except Exception as exc:  # noqa: BLE001
            print(f"{name:<26} FAILED: {type(exc).__name__}: {exc}")
            continue
        rows.append(r)
        cols = "".join(f"{r[f'T{t}_us']:>9.0f}" for t in ts)
        print(f"{r['variant']:<26}{r['build_s']:>9.1f}{cols}", flush=True)
    if rows:
        best = min(rows, key=lambda r: r["T1_us"])
        print(f"\nbest T1: {best['variant']} {best['T1_us']:.0f} us")
        if ts[0] == 1 and 4 in ts:
            best4 = min(rows, key=lambda r: r["T4_us"])
            print(f"best T4: {best4['variant']} {best4['T4_us']:.0f} us")
        for t in ts:
            bt = min(rows, key=lambda r: r[f"T{t}_us"])
            print(f"best T{t}: {bt['variant']} {bt[f'T{t}_us']:.0f} us")
    return 0


if __name__ == "__main__":
    sys.exit(main())
