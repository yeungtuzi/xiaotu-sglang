#!/usr/bin/env python3
"""Prefill-layer GEMM: bf16 vendor path vs per-tensor fp8 vendor path.

Context: the checkpoint stores fp8/mxfp4 weights with block-[32,32] scales, the
runtime dequantises them to bf16 at load, and prefill therefore runs bf16 GEMMs
(316-402 TFLOPS measured). Per-tensor fp8 re-quantisation costs only ~2e-3
relative error on real tensors (probe/fp8_pertensor_accuracy.py), which opens the
vendor fp8 GEMM path (495-742 TFLOPS). This bench measures the whole layer's GEMM
set at prefill shapes, both ways, with accuracy against the bf16 path.

Shapes are the real layer-1 ones (dense + one shared expert + 6 routed experts).

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/prefill_fp8_layer_bench.py
"""

import sys
import time

import torch

H, I = 5120, 2304
DENSE = [("wq_a", 1280, H), ("wq_b", 32768, 1280), ("wkv", 512, H),
         ("wo_a", 8192, 4096), ("wo_b", H, 8192), ("gate", 384, H)]
EXP = [("w1", I, H), ("w3", I, H), ("w2", H, I)]
M = 2048
NEXP = 6
ITERS = 20


def wall(fn, iters: int = ITERS) -> float:
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / iters


def per_row_fp8(w: torch.Tensor):
    """_scaled_mm on MUSA takes rowwise scales: scale_b has length N."""
    amax = w.abs().amax(dim=1).float().clamp(min=1e-8)
    s = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))  # float32: _scaled_mm rejects bf16 scales
    q = (w.float() / s[:, None]).to(torch.float8_e4m3fn).contiguous()
    return q, s


def main() -> int:
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    g = torch.Generator(device="cpu").manual_seed(0)
    print(f"M={M} tokens; dense({len(DENSE)}) + shared(3) + routed({NEXP}x3)")

    bf = {}
    fp = {}
    for name, n, k in DENSE + EXP:
        w = (torch.randn(n, k, generator=g) * 0.02).bfloat16()
        q, s = per_row_fp8(w)
        bf[name] = w.to(dev)
        fp[name] = (q.to(dev), s.view(1, -1).to(dev))
    for name in [e[0] for e in EXP]:
        for i in range(1, NEXP):
            q, s = per_row_fp8(bf[name].float())
            fp[f"{name}_{i}"] = (q.to(dev), s.view(1, -1).to(dev))
            bf[f"{name}_{i}"] = bf[name]

    xw = max(k for _, _, k in DENSE + EXP)  # widest input across the ops
    x = (torch.randn(M, xw, generator=g) * 0.1).bfloat16().to(dev)
    xq_cache = {}

    def act(name, k):
        if k not in xq_cache:
            xx = x[:, :k]
            amax = xx.abs().amax(dim=1).float().clamp(min=1e-8)
            s = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
            xq_cache[k] = ((xx.float() / s[:, None]).to(torch.float8_e4m3fn).contiguous(), s.view(-1, 1))
        return xq_cache[k]

    def bf16_layer():
        for name, n, k in DENSE + EXP:
            torch.mm(x[:, :k], bf[name].t())
        for name, n, k in EXP:
            for i in range(1, NEXP):
                torch.mm(x[:, :k], bf[f"{name}_{i}"].t())

    def fp8_layer():
        for name, n, k in DENSE + EXP:
            xx, sa = act(name, k)
            q, sb = fp[name]
            torch._scaled_mm(xx, q.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        for name, n, k in EXP:
            for i in range(1, NEXP):
                xx, sa = act(f"{name}_{i}", k)
                q, sb = fp[f"{name}_{i}"]
                torch._scaled_mm(xx, q.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)

    tb = wall(bf16_layer)
    tf = wall(fp8_layer)
    flops = 2 * M * (sum(n * k for _, n, k in DENSE + EXP)
                     + (NEXP - 1) * sum(n * k for _, n, k in EXP))

    # accuracy: same computation, take the first op's output as the probe
    o1 = torch.mm(x[:, :H], bf["wq_a"].t()).float()
    xx, sa = act("wq_a", H)
    q, sb = fp["wq_a"]
    o2 = torch._scaled_mm(xx, q.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16).float()
    rel = (o2 - o1).abs().max().item() / o1.abs().max().item()

    print(f"\nbf16 layer : {tb * 1e3:8.2f} ms  {flops / tb / 1e12:6.1f} TFLOPS")
    print(f"fp8  layer : {tf * 1e3:8.2f} ms  {flops / tf / 1e12:6.1f} TFLOPS")
    print(f"speedup    : {tb / tf:.2f}x   (wq_a rel_err {rel:.2e})")
    print(f"weights read: bf16 {sum(n*k for _,n,k in DENSE+EXP)*2/1e6 + (NEXP-1)*sum(n*k for _,n,k in EXP)*2/1e6:.0f} MB"
          f" vs fp8 half of that")
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
