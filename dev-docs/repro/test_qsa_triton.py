#!/usr/bin/env python3
"""Triton 版 QSA 稀疏 decode：与 torch 参考比对 + 计时。"""
import torch

from sglang.srt.layers.attention.qsa.qfnmx_triton import qsa_sparse_decode_triton

torch.musa.set_device(0)
torch.manual_seed(5)
S, KV, D, QH, TOPK = 1 << 16, 1, 256, 12, 2051
q = torch.randn(1, QH, D, dtype=torch.bfloat16, device="musa")
k = torch.randn(S, KV, D, dtype=torch.bfloat16, device="musa")
v = torch.randn(S, KV, D, dtype=torch.bfloat16, device="musa")
slots = torch.randperm(S)[:TOPK].to(torch.int32).unsqueeze(0).to("musa")
scale = D ** -0.5

out = qsa_sparse_decode_triton(q, k, v, slots, scale)
torch.musa.synchronize()

sl = slots[0].long()
repeats = QH // KV
keys = k.index_select(0, sl).repeat_interleave(repeats, dim=1).float()
vals = v.index_select(0, sl).repeat_interleave(repeats, dim=1).float()
sc = torch.einsum("hd,khd->hk", q[0].float(), keys) * scale
pr = torch.softmax(sc, dim=-1)
ref = torch.einsum("hk,khd->hd", pr, vals).to(torch.bfloat16)
print(f"max|diff| = {(out[0].float()-ref.float()).abs().max().item():.5f} (量级 {ref.float().abs().max():.3f})")


def bench(fn, n=50):
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / n * 1000


for sp in (8, 16, 32):
    t = bench(lambda: qsa_sparse_decode_triton(q, k, v, slots, scale, splits=sp))
    print(f"splits={sp:2d}: {t:7.1f} µs")
t_ref = bench(lambda: torch.einsum("hk,khd->hd", torch.softmax(torch.einsum(
    "hd,khd->hk", q[0].float(), k.index_select(0, sl).repeat_interleave(repeats, dim=1).float()) * scale,
    dim=-1), v.index_select(0, sl).repeat_interleave(repeats, dim=1).float()).to(torch.bfloat16), 20)
print(f"torch 参考: {t_ref:.1f} µs")
