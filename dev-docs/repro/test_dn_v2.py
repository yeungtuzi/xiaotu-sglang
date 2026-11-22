#!/usr/bin/env python3
"""dn v1 vs v2（uint4 向量读）：正确性 + 图内计时。"""
import ctypes

import torch

lib = ctypes.CDLL("/home/mccuseradmin/s5000/transfer/libqfnmx_moe.so")
U, I32, F = ctypes.c_uint64, ctypes.c_int32, ctypes.c_float
for nm in ("qfnmx_moe_dn_run", "qfnmx_moe_dn_v2_run"):
    fn = getattr(lib, nm)
    fn.restype = ctypes.c_int
    fn.argtypes = [U, U, U, U, U, U, U] + [I32] * 4

torch.musa.set_device(0)
dev = "musa"
I, H, topk, M = 640, 2560, 10, 1
E = 512
W = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
S = torch.randint(100, 130, (E, H, I // 32), dtype=torch.uint8, device=dev)
ids = torch.randint(0, E, (M * topk,), dtype=torch.int32, device=dev)
wts = torch.rand(M * topk, dtype=torch.float32, device=dev) * 0.1
act = torch.randn(M * topk, I, dtype=torch.float32, device=dev) * 0.1
out1 = torch.zeros(M, H, dtype=torch.float32, device=dev)
out2 = torch.zeros(M, H, dtype=torch.float32, device=dev)
st = torch.musa.current_stream().musa_stream

lib.qfnmx_moe_dn_run(st, act.data_ptr(), W.data_ptr(), S.data_ptr(), ids.data_ptr(),
                     wts.data_ptr(), out1.data_ptr(), I, H, topk, M)
lib.qfnmx_moe_dn_v2_run(st, act.data_ptr(), W.data_ptr(), S.data_ptr(), ids.data_ptr(),
                        wts.data_ptr(), out2.data_ptr(), I, H, topk, M)
torch.musa.synchronize()
d = (out1 - out2).abs()
rel = (d.max() / out1.abs().max().clamp(min=1e-6)).item()
print(f"v1 vs v2: max|diff|={d.max().item():.5f} rel={rel:.3e}")


def time_graph(fn, rep=1000):
    for _ in range(20):
        fn()
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(rep):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / rep * 1000


nbytes = M * topk * (H * I // 2 + H * I // 32)
for nm, out in (("v1", out1), ("v2", out2)):
    f = lib.qfnmx_moe_dn_run if nm == "v1" else lib.qfnmx_moe_dn_v2_run
    t = time_graph(lambda: f(st, act.data_ptr(), W.data_ptr(), S.data_ptr(), ids.data_ptr(),
                            wts.data_ptr(), out.data_ptr(), I, H, topk, M))
    print(f"dn {nm}: {t:6.1f} µs -> {nbytes/(t*1e-6)/1e9:6.1f} GB/s")
