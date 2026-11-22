#!/usr/bin/env python3
"""单行 top-k：与 torch.topk 比集合一致性 + 计时（eager 含基线）。"""
import torch

from sglang.srt.layers.attention.qsa.qfnmx_topk import qfnmx_topk_single_row

torch.musa.set_device(0)
dev = "musa"
K = 512
for n, ln in ((1024, 1024), (2048, 2048), (2048, 1300)):
    logits = torch.randn(1, n, dtype=torch.float32, device=dev)
    lengths = torch.tensor([ln], dtype=torch.int32, device=dev)
    out = torch.full((1, K), -1, dtype=torch.int32, device=dev)
    qfnmx_topk_single_row(logits, lengths, out, K)
    torch.musa.synchronize()
    ref = torch.topk(logits[0, :ln], K).indices.to(torch.int32)
    got = out[0]
    ok = set(got.tolist()) == set(ref.tolist())
    n_neg = int((got < 0).sum())
    print(f"n={n} len={ln}: 集合一致={ok} 负数={n_neg} (应 0)")


def bench(fn, n=300):
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / n * 1000


logits = torch.randn(1, 1024, dtype=torch.float32, device=dev)
lengths = torch.tensor([1024], dtype=torch.int32, device=dev)
out = torch.full((1, K), -1, dtype=torch.int32, device=dev)
t = bench(lambda: qfnmx_topk_single_row(logits, lengths, out, K))
print(f"qfnmx_topk (n=1024,k=512): {t:6.1f} µs  (fast_topk 实测 218.1，torch.sort 46.7)")
