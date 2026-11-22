#!/usr/bin/env python3
"""QSA split-K 版本：正确性 + 与参考的速度对比。"""
import ctypes

import torch

lib = ctypes.CDLL("/home/mccuseradmin/s5000/transfer/libqfnmx_qsa2.so")
U, I32, F = ctypes.c_uint64, ctypes.c_int32, ctypes.c_float
lib.qfnmx_qsa2_run.restype = ctypes.c_int
lib.qfnmx_qsa2_run.argtypes = [U, U, U, U, U, U, U, I32, I32, I32, I32, I32, F, I32]

torch.musa.set_device(0)
torch.manual_seed(5)
S, KV, D, QH, TOPK = 1 << 16, 2, 256, 24, 2048
q = torch.randn(QH, D, dtype=torch.bfloat16)
k = torch.randn(S, KV, D, dtype=torch.bfloat16)
v = torch.randn(S, KV, D, dtype=torch.bfloat16)
slots = torch.randperm(S)[:TOPK].to(torch.int32)
scale = D ** -0.5
dev = "musa"
q_d, k_d, v_d, sl_d = q.to(dev), k.to(dev), v.to(dev), slots.to(dev)
out = torch.zeros(QH, D, dtype=torch.bfloat16, device=dev)
SPLITS = 16
_parts = {}


def part_for(sp):
    b = _parts.get(sp)
    if b is None:
        b = torch.zeros(QH * sp * D + QH * sp * 2, dtype=torch.float32, device=dev)
        _parts[sp] = b
    return b


st = torch.musa.current_stream().musa_stream


def run(sp):
    lib.qfnmx_qsa2_run(st, q_d.data_ptr(), k_d.data_ptr(), v_d.data_ptr(), sl_d.data_ptr(),
                       out.data_ptr(), part_for(sp).data_ptr(), QH, KV, D, TOPK, KV * D, scale, sp)


run(SPLITS)
torch.musa.synchronize()
sl = sl_d.long()
repeats = QH // KV
keys = k_d.index_select(0, sl).repeat_interleave(repeats, dim=1).float()
vals = v_d.index_select(0, sl).repeat_interleave(repeats, dim=1).float()
sc = torch.einsum("hd,khd->hk", q_d.float(), keys) * scale
pr = torch.softmax(sc, dim=-1)
ref = torch.einsum("hk,khd->hd", pr, vals).to(torch.bfloat16)
print(f"max|diff| = {(out.float()-ref.float()).abs().max().item():.5f} (量级 {ref.float().abs().max():.3f})")


def bench(fn, n=100):
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / n * 1000


for sp in (8, 16, 32):
    t = bench(lambda: run(sp))
    print(f"SPLITS={sp:2d}: {t:7.1f} µs")
t_ref = bench(lambda: torch.einsum("hk,khd->hd", torch.softmax(
    torch.einsum("hd,khd->hk", q_d.float(),
                 k_d.index_select(0, sl).repeat_interleave(repeats, dim=1).float()) * scale, dim=-1),
    v_d.index_select(0, sl).repeat_interleave(repeats, dim=1).float()).to(torch.bfloat16), 20)
print(f"torch 参考: {t_ref:.1f} µs")
