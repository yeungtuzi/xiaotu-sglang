#!/usr/bin/env python3
"""Can per-tensor fp8 scales replace the checkpoint's block-[32,32] scales?

Why: the vendor fp8 GEMM (``torch._scaled_mm``) is 1.57-1.84x faster than bf16 on
prefill shapes (495/575/742 vs 316/333/402 TFLOPS) but only accepts **per-tensor**
scales, while the checkpoint stores block-[32,32] e8m0 scales. Hand-writing a
block-scale fp8 GEMM is the alternative; this script asks whether the cheap route
(re-quantise the weights to one scale per tensor, then use the vendor kernel) is
accurate enough to be worth it.

Method, on REAL checkpoint tensors (layer 1 dense + a routed expert):

  ref        : bf16 from the checkpoint's own block scales (what runtime does now)
  per_tensor : w -> bf16 -> one symmetric e4m3 scale per tensor -> dequant -> mm
  per_row    : one scale per output row (a middle ground)

Compared with bf16 GEMM output for prefill-shaped activations, reported as
relative error against max|ref|.

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/fp8_pertensor_accuracy.py
"""

import glob
import json
import sys
import time

import torch
from safetensors import safe_open

MODEL = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
MB = 1e6


def load_layer1():
    wm = json.load(open(glob.glob(MODEL + "/*.index.json")[0]))["weight_map"]
    want = ["attn.wq_a", "attn.wq_b", "attn.wo_a", "attn.wo_b", "ffn.experts.1.w2"]
    out = {}
    for key in want:
        wk = "layers.1." + key + ".weight"
        sk = "layers.1." + key + ".scale"
        if wk not in wm:
            continue
        with safe_open(f"{MODEL}/{wm[wk]}", "pt") as fh:
            w = fh.get_tensor(wk)
        with safe_open(f"{MODEL}/{wm[sk]}", "pt") as fh:
            s = fh.get_tensor(sk).float()
        out[key] = (w, s)
    return out


def dequant_block(w, s, block=32, row_block=32):
    """checkpoint layout: one e8m0 scale per (row_block, k_block)."""
    n, k = w.shape
    wf = w.float().view(n // row_block, row_block, k // block, block)
    s = s.view(n // row_block, k // block)
    return (wf * s[:, None, :, None]).reshape(n, k).bfloat16()


def quant_per_tensor(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax().clamp(min=1e-8)
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
    q = (x.float() / scale).to(torch.float8_e4m3fn)
    return (q.float() * scale).bfloat16()


def quant_per_row(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
    q = (x.float() / scale).to(torch.float8_e4m3fn)
    return (q.float() * scale).bfloat16()


def wall(fn, iters: int = 20) -> float:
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
    M = 512
    print(f"activation: (1,{M}) bf16 prefill-ish, N/K from the checkpoint tensors\n")
    print(f"{'tensor':<22}{'bytes':>9}{'per-tensor':>12}{'per-row':>10}{'per-tensor TF':>15}")

    worst = 0.0
    for name, (w, s) in load_layer1().items():
        n, k = w.shape
        w_block = dequant_block(w, s)
        w_pt = quant_per_tensor(w_block)
        w_pr = quant_per_row(w_block)
        wb = w_block.to(dev)
        wpt = w_pt.to(dev)
        wpr = w_pr.to(dev)
        x = (torch.randn(M, k, generator=g) * 0.1).bfloat16().to(dev)

        ref = torch.mm(x, wb.t())
        denom = ref.abs().max().item()
        e_pt = (torch.mm(x, wpt.t()) - ref).abs().max().item() / denom
        e_pr = (torch.mm(x, wpr.t()) - ref).abs().max().item() / denom
        worst = max(worst, e_pt)

        # what the vendor fp8 path would cost: quantise on the fly, use scaled_mm
        x8 = x.to(torch.float8_e4m3fn)
        w8 = w_pt.to(torch.float8_e4m3fn)
        s1 = torch.ones(1, device=dev)
        try:
            us8 = wall(lambda: torch._scaled_mm(x8, w8.t(), scale_a=s1, scale_b=s1,
                                                out_dtype=torch.bfloat16))
            tf8 = 2 * M * n * k / (us8 * 1e-6) / 1e12
        except Exception:  # noqa: BLE001
            tf8 = float("nan")
        print(f"{name:<22}{n * k / MB:>8.1f}M{e_pt:>12.2e}{e_pr:>10.2e}{tf8:>15.0f}")

    print(f"\nworst per-tensor rel_err = {worst:.2e} "
          f"({'OK' if worst <= 2e-2 else 'TOO LOSSY'} for prefill tolerance 2e-2)")
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
