#!/usr/bin/env python3
"""HC down 投影 [1,10240]@[10240,320]：自研 kernel vs 厂商。"""
import ctypes
import torch

LIB = "/home/mccuseradmin/s5000/transfer/libqfnmx_hc.so"
ar = ctypes.CDLL(LIB)
ar.qfnmx_hc_down_run.restype = ctypes.c_int
ar.qfnmx_hc_down_run.argtypes = [ctypes.c_uint64] * 4 + [ctypes.c_int] * 3

torch.musa.set_device(0)
K, L = 10240, 320
g = torch.Generator(device="cpu")
g.manual_seed(21)
x = torch.randn(1, K, generator=g).to(torch.bfloat16).to("musa")
w = (torch.randn(L, K, generator=g) * 0.02).to(torch.bfloat16).to("musa")
out = torch.zeros(1, L, dtype=torch.float32, device="musa")
stream = torch.musa.current_stream().musa_stream

rc = ar.qfnmx_hc_down_run(stream, x.data_ptr(), w.data_ptr(), out.data_ptr(), 1, K, L)
torch.musa.synchronize()
ref = x.float() @ w.float().T
print(f"rc={rc} max|diff| = {(out - ref).abs().max().item():.5f} (量级 {ref.abs().max():.3f})")


def bench(fn, n=200):
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / n * 1000


t_mine = bench(lambda: ar.qfnmx_hc_down_run(stream, x.data_ptr(), w.data_ptr(), out.data_ptr(), 1, K, L))
t_torch = bench(lambda: x @ w.T)
print(f"自研 {t_mine:.1f} µs | 厂商 {t_torch:.1f} µs | 加速 {t_torch/t_mine:.1f}×")
