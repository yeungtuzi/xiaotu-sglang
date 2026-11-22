#!/usr/bin/env python3
"""QSA indexer decode 三段成本（eager，含发射开销基线，用于粗排）。"""
import torch

from sglang.kernels.ops.attention.fast_topk import fast_topk
from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices

torch.musa.set_device(0)
dev = "musa"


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


tiny = torch.zeros(8, device=dev)
t_base = bench(lambda: tiny.add_(1.0))
print(f"发射开销基线(单 kernel) {t_base:6.1f} µs")

for keys, topk, ratio in ((1024, 512, 4), (2048, 512, 4)):
    logits = torch.randn(1, keys, dtype=torch.float32, device=dev)
    lengths = torch.tensor([keys], dtype=torch.int32, device=dev)
    bi = torch.randint(0, topk, (1, topk), dtype=torch.int32, device=dev)
    qpos = torch.tensor([4095], dtype=torch.int32, device=dev)
    seqlens = torch.tensor([4096], dtype=torch.int32, device=dev)
    t_topk = bench(lambda: fast_topk(logits, lengths, topk=topk, row_starts=None))
    t_exp = bench(lambda: expand_qsa_block_indices(
        bi, qpos, seqlens, compress_ratio=ratio, token_topk=topk * ratio, sort_input=False))
    t_sort = bench(lambda: torch.sort(logits, dim=-1, descending=True))
    print(f"keys={keys} topk={topk}: fast_topk {t_topk:6.1f} | expand {t_exp:6.1f} | "
          f"torch.sort {t_sort:6.1f} µs  (净={t_topk-t_base:5.1f}, {t_exp-t_base:5.1f})")
