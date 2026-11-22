#!/usr/bin/env python3
"""QSA 稀疏 decode 融合 kernel vs torch 参考。"""
import ctypes
import time

import torch

lib = ctypes.CDLL("/home/mccuseradmin/s5000/transfer/libqfnmx_qsa.so")
U, I32, F = ctypes.c_uint64, ctypes.c_int32, ctypes.c_float
lib.qfnmx_qsa_decode_run.restype = ctypes.c_int
lib.qfnmx_qsa_decode_run.argtypes = [U, U, U, U, U, U, I32, I32, I32, I32, I32, F]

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
st = torch.musa.current_stream().musa_stream
rc = lib.qfnmx_qsa_decode_run(st, q_d.data_ptr(), k_d.data_ptr(), v_d.data_ptr(),
                              sl_d.data_ptr(), out.data_ptr(), QH, KV, D, TOPK, KV * D, scale)
torch.musa.synchronize()

# 参考（与 qsa_sparse_attention_reference 同语义）
sl = sl_d.long()
repeats = QH // KV
keys = k_d.index_select(0, sl).repeat_interleave(repeats, dim=1).float()
vals = v_d.index_select(0, sl).repeat_interleave(repeats, dim=1).float()
sc = torch.einsum("hd,khd->hk", q_d.float(), keys) * scale
pr = torch.softmax(sc, dim=-1)
ref = torch.einsum("hk,khd->hd", pr, vals).to(torch.bfloat16)
print(f"rc={rc} max|diff| = {(out.float()-ref.float()).abs().max().item():.5f} "
      f"(量级 {ref.float().abs().max():.3f})")


def bench(fn, n=50):
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / n * 1000


t_mine = bench(lambda: lib.qfnmx_qsa_decode_run(st, q_d.data_ptr(), k_d.data_ptr(), v_d.data_ptr(),
                                               sl_d.data_ptr(), out.data_ptr(), QH, KV, D, TOPK,
                                               KV * D, scale))


def ref_once():
    keys = k_d.index_select(0, sl).repeat_interleave(repeats, dim=1).float()
    vals = v_d.index_select(0, sl).repeat_interleave(repeats, dim=1).float()
    sc = torch.einsum("hd,khd->hk", q_d.float(), keys) * scale
    pr = torch.softmax(sc, dim=-1)
    return torch.einsum("hk,khd->hd", pr, vals).to(torch.bfloat16)


t_ref = bench(ref_once, 20)
print(f"融合 kernel {t_mine:.1f} µs | torch 参考 {t_ref:.1f} µs | 加速 {t_ref/t_mine:.1f}×")
