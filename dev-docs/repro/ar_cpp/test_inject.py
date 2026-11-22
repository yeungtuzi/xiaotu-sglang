#!/usr/bin/env python3
"""HC combine 门控投影 [1,10240]@[10240,4]：自研 kernel vs 厂商 GEMV。"""
import ctypes
import torch

LIB = "/home/mccuseradmin/s5000/transfer/libqfnmx_hc.so"
ar = ctypes.CDLL(LIB)
ar.qfnmx_hc_inject_run.restype = ctypes.c_int
ar.qfnmx_hc_inject_run.argtypes = [ctypes.c_uint64] * 4 + [ctypes.c_int] * 2

torch.musa.set_device(0)
K, HC = 10240, 4
g = torch.Generator(device="cpu")
g.manual_seed(9)
x = torch.randn(K, generator=g).to(torch.bfloat16).to("musa")
w = (torch.randn(4, K, generator=g) * 0.02).to(torch.bfloat16).to("musa")
out = torch.zeros(4, dtype=torch.float32, device="musa")
stream = torch.musa.current_stream().musa_stream

rc = ar.qfnmx_hc_inject_run(stream, x.data_ptr(), w.data_ptr(), out.data_ptr(), K, HC)
torch.musa.synchronize()
ref = (x.float() @ w.float().T) / HC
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


t_mine = bench(lambda: ar.qfnmx_hc_inject_run(stream, x.data_ptr(), w.data_ptr(), out.data_ptr(), K, HC))
t_torch = bench(lambda: (x @ w.T) / HC)
print(f"自研 {t_mine:.1f} µs | 厂商 {t_torch:.1f} µs | 加速 {t_torch/t_mine:.1f}×")
