#!/usr/bin/env python3
"""GDN short-conv 融合 kernel vs torch 参考。"""
import ctypes

import torch

lib = ctypes.CDLL("/home/mccuseradmin/s5000/transfer/libqfnmx_gdn_conv.so")
U, I32 = ctypes.c_uint64, ctypes.c_int32
lib.qfnmx_gdn_conv_run.restype = ctypes.c_int
lib.qfnmx_gdn_conv_run.argtypes = [U, U, U, U, U, U, I32, I32]

torch.musa.set_device(0)
torch.manual_seed(3)
S, C, T = 8, 8192, 2
slots = torch.tensor([5, 2], dtype=torch.int32)
st = torch.randn(S, C, 3, dtype=torch.bfloat16)
x = torch.randn(T, C, dtype=torch.bfloat16)
w = torch.randn(C, 4, dtype=torch.bfloat16)

dev = "musa"
st_d, x_d, w_d, idx_d = st.to(dev), x.to(dev), w.to(dev), slots.to(dev)
out_d = torch.zeros(T, C, dtype=torch.bfloat16, device=dev)
st_before = st_d.clone()
st = torch.musa.current_stream().musa_stream

rc = lib.qfnmx_gdn_conv_run(st, x_d.data_ptr(), w_d.data_ptr(), st_d.data_ptr(),
                            idx_d.data_ptr(), out_d.data_ptr(), T, C)
torch.musa.synchronize()

# 参考
conv_in = torch.cat([st_before[slots.long()].float(), x_d.float().unsqueeze(-1)], dim=-1)  # [T,C,4]
ref = torch.nn.functional.conv1d(conv_in, w_d.float().unsqueeze(1), groups=C).squeeze(-1)
ref = torch.nn.functional.silu(ref)
print(f"rc={rc} out max|diff| = {(out_d.float()-ref).abs().max().item():.5f} (量级 {ref.abs().max():.3f})")

# 状态更新检查
exp_state = torch.stack([st_before[slots.long()][:, :, 1], st_before[slots.long()][:, :, 2], x_d], dim=-1)
got = st_d[slots.long()].float()
print(f"state max|diff| = {(got-exp_state.float()).abs().max().item():.5f}")


def bench(fn, n=200):
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / n * 1000


t_mine = bench(lambda: lib.qfnmx_gdn_conv_run(st, x_d.data_ptr(), w_d.data_ptr(), st_d.data_ptr(),
                                              idx_d.data_ptr(), out_d.data_ptr(), T, C))
t_ref = bench(lambda: torch.nn.functional.silu(
    torch.nn.functional.conv1d(
        torch.cat([st_d[slots.long()], x_d.unsqueeze(-1)], dim=-1), w_d.unsqueeze(1), groups=C).squeeze(-1)))
print(f"融合 {t_mine:.2f} µs | torch 链(3 kernel) {t_ref:.2f} µs | 加速 {t_ref/t_mine:.1f}×")
