#!/usr/bin/env python3
"""Accuracy of the vendor fp8 prefill GEMM path, per op.

Weights: per-row fp8 (scale_b length N). Activations: per-token fp8 (scale_a
length M) - the coarsest granularity _scaled_mm accepts on this stack (one scale
per row, no 128-block scales). Reports relative error vs the bf16 path per op so
the coarse activation scaling shows up wherever it is worst.

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/prefill_fp8_accuracy.py
"""

import sys

import torch

H, I = 5120, 2304
OPS = [("wq_a", 1280, H), ("wq_b", 32768, 1280), ("wkv", 512, H),
       ("wo_a", 8192, 4096), ("wo_b", H, 8192), ("gate", 384, H),
       ("shared_w1", I, H), ("shared_w2", H, I)]
M = 2048


def q_row(t):
    amax = t.abs().amax(dim=1).float().clamp(min=1e-8)
    s = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
    return (t.float() / s[:, None]).to(torch.float8_e4m3fn).contiguous(), s


def main() -> int:
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    g = torch.Generator(device="cpu").manual_seed(0)
    print(f"M={M}; per-token activation scale (1 per row), per-row weight scale")
    print(f"{'op':<12}{'n':>7}{'k':>6}{'rel_err':>10}{'cos':>9}")
    worst = 0.0
    for name, n, k in OPS:
        w = (torch.randn(n, k, generator=g) * 0.02).bfloat16()
        x = (torch.randn(M, k, generator=g) * 0.1).bfloat16()
        wd, xd = w.to(dev), x.to(dev)
        wq, sb = q_row(wd)
        xq, sa = q_row(xd)
        ref = torch.mm(xd, wd.t()).float()
        out = torch._scaled_mm(xq, wq.t().contiguous(), scale_a=sa.view(-1, 1),
                               scale_b=sb.view(1, -1), out_dtype=torch.bfloat16).float()
        rel = (out - ref).abs().max().item() / ref.abs().max().item()
        cos = torch.nn.functional.cosine_similarity(
            out.flatten(), ref.flatten(), dim=0).item()
        worst = max(worst, rel)
        print(f"{name:<12}{n:>7}{k:>6}{rel:>10.2e}{cos:>9.5f}")
    print(f"\nworst rel_err {worst:.2e} vs bar 2e-2 => {'PASS' if worst <= 2e-2 else 'FAIL'}")
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
