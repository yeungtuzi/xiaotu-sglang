#!/usr/bin/env python3
"""HC mix 自研 kernel：与 torch（厂商 _gemv 路径）对比正确性与延迟。

形状取自 checkpoint 实测：down [320,10240]、up [10240,320]，rows=4（decode）。
用法：MUSA_VISIBLE_DEVICES=0 python test_hc.py
"""
import ctypes
import os
import time

import torch

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libqfnmx_hc.so")
ar = ctypes.CDLL(LIB)
ar.qfnmx_hc_mix_run.restype = ctypes.c_int
ar.qfnmx_hc_mix_run.argtypes = [ctypes.c_uint64] * 6 + [ctypes.c_int] * 4

torch.musa.set_device(0)
ROWS, K, L, N = 4, 10240, 320, 10240

g = torch.Generator(device="cpu")
g.manual_seed(3)
x = torch.randn(ROWS, K, generator=g).to(torch.bfloat16).to("musa")
wd = (torch.randn(L, K, generator=g) * 0.02).to(torch.bfloat16).to("musa")
wuT = (torch.randn(L, N, generator=g) * 0.05).to(torch.bfloat16).to("musa")
y = torch.zeros(ROWS, L, dtype=torch.float32, device="musa")
out = torch.zeros(ROWS, N, dtype=torch.bfloat16, device="musa")

stream = torch.musa.current_stream().musa_stream
rc = ar.qfnmx_hc_mix_run(stream, x.data_ptr(), wd.data_ptr(), wuT.data_ptr(),
                         y.data_ptr(), out.data_ptr(), K, L, N, 0)
torch.musa.synchronize()
print(f"launch rc={rc}")

with torch.no_grad():
    ref_y = x.float() @ wd.float().T
    ref = (ref_y @ wuT.float()).to(torch.bfloat16)

dy = (y - ref_y).abs().max().item()
d = (out.float() - ref.float()).abs().max().item()
print(f"max|y-ref| = {dy:.5f}   max|out-ref| = {d:.5f}  (ref 量级 {ref.float().abs().max():.3f})")

def run_mode(mode):
    return lambda: ar.qfnmx_hc_mix_run(stream, x.data_ptr(), wd.data_ptr(), wuT.data_ptr(),
                                       y.data_ptr(), out.data_ptr(), K, L, N, mode)


def bench(fn, n=50):
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / n

def run_mode(mode):
    return lambda: ar.qfnmx_hc_mix_run(stream, x.data_ptr(), wd.data_ptr(), wuT.data_ptr(),
                                       y.data_ptr(), out.data_ptr(), K, L, N, mode)

t_down = bench(run_mode(1))
t_up = bench(run_mode(2))
t_mine = bench(run_mode(0))
def torch_path():
    t = x @ wd.T
    return t @ wuT
t_torch = bench(torch_path)
print(f"  分段: down {t_down*1000:.1f} µs + up {t_up*1000:.1f} µs")
print(f"自研 kernel: {t_mine*1000:.1f} µs/mix | torch(厂商 GEMV): {t_torch*1000:.1f} µs/mix "
      f"| 加速 {t_torch/t_mine:.2f}×")
