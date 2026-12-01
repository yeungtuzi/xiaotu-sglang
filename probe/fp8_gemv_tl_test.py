#!/usr/bin/env python3
"""Unit test for tools/fp8_gemv_tl.py — numerics for all three FP8 paths.

Each path must reproduce the bf16 reference within the fp8 quantisation budget:
  simt / batched : weights-only fp8  => rel err ~1e-4 (bf16 rounding)
  mma            : weights + x fp8   => rel err ~3e-2 (x is quantised too)

Also asserts the module defaults to 'off' so decode keeps bf16 unless a caller
opts in (user decision 2026-12-01: fp8 cannot beat bf16 at saturated bandwidth).

Run on a free GPU (GPU2):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/fp8_gemv_tl_test.py
"""

from __future__ import annotations

import os
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))

import fp8_gemv_tl as tl  # noqa: E402

SHAPES = [("wq_b", 2048, 1280), ("ex_w1", 1024, 5120), ("ex_w2", 2048, 2304)]
TOL = {"simt": 5e-3, "batched": 5e-3, "mma": 6e-2}


def make(n: int, k: int, dev, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn(n, k, generator=g) * 0.02
    wq = w.to(torch.float8_e4m3fn)
    s = (w.view(n // 32, 32, k // 32, 32).abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-8)
    # fp32 reference from the dequantised weights: an fp16/bf16 reference would
    # round the answer itself and swamp the comparison (decode outputs are ~1e-5)
    w_ref = (wq.float().view(n // 32, 32, k // 32, 32) * s[:, None, :, None]).view(n, k)
    x = torch.randn(1, k, generator=g) * 0.1
    return (
        wq.to(dev), s.float().to(dev), w_ref.bfloat16().to(dev),
        x.bfloat16().to(dev),
    )


def main() -> int:
    dev = torch.device("musa", 0)
    torch.musa.set_device(0)
    fails = 0

    print("[env] default path must be off")
    os.environ.pop("XTS_FP8_GEMV_PATH", None)
    if tl.path() != "off":
        print(f"  [FAIL] default path is {tl.path()!r}, expected 'off'")
        fails += 1
    else:
        print("  [OK ] off")

    for name, n, k in SHAPES:
        wq, s, w_ref, x = make(n, k, dev)
        ref = torch.mm(x.float(), w_ref.float().t())

        out = tl.fp8_gemv(x, wq, s)
        e = ((out.float() - ref).abs().max() / ref.abs().max()).item()
        ok = e < TOL["simt"]
        fails += not ok
        print(f"  [{'OK ' if ok else 'FAIL'}] simt    {name} {n}x{k} rel_err={e:.2e}")

        wb = wq.unsqueeze(0).repeat(6, 1, 1)
        sb = s.unsqueeze(0).repeat(6, 1, 1)
        outb = tl.fp8_gemv_batched(x, wb, sb)
        eb = ((outb.float() - ref).abs().max() / ref.abs().max()).item()
        okb = eb < TOL["batched"] and outb.shape == (6, 1, n)
        fails += not okb
        print(f"  [{'OK ' if okb else 'FAIL'}] batched {name} B=6 rel_err={eb:.2e}")

        outm = tl.fp8_gemv_mma(x, wq, s)
        em = ((outm.float() - ref).abs().max() / ref.abs().max()).item()
        okm = em < TOL["mma"]
        fails += not okm
        print(f"  [{'OK ' if okm else 'FAIL'}] mma     {name} rel_err={em:.2e}")

    print("ALL PASS" if fails == 0 else f"{fails} FAILED")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
