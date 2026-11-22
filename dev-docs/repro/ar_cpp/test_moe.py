#!/usr/bin/env python3
"""自研 MXFP4 小 M MoE kernel vs torch 参考（同 pack 约定）。"""
import ctypes

import torch

LIB = "/home/mccuseradmin/s5000/transfer/libqfnmx_moe.so"
lib = ctypes.CDLL(LIB)
U, I32 = ctypes.c_uint64, ctypes.c_int32
for fn, sig in (
    ("qfnmx_moe_gu_run", [U, U, U, U, U, U, U, I32, I32, I32]),     # stream,x,w,s,ids,tok,act,K,N,ns
    ("qfnmx_moe_dn_run", [U, U, U, U, U, U, U, I32, I32, I32, I32]),  # stream,act,w,s,ids,wts,out,I,H,topk,M
):
    getattr(lib, fn).restype = ctypes.c_int
    getattr(lib, fn).argtypes = sig

E2M1 = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., 0., -.5, -1., -1.5, -2., -3., -4., -6.])


def dequant(w_packed, s, N, K):
    """w_packed [E, N, K/2] u8, s [E, N, K/32] u8 -> [E, N, K] float"""
    E = w_packed.shape[0]
    tbl = E2M1.to(w_packed.device)
    lo = tbl[(w_packed & 0xF).long()]
    hi = tbl[((w_packed >> 4) & 0xF).long()]
    w = torch.stack([lo, hi], dim=-1).reshape(E, N, K)
    scale = torch.pow(2.0, s.to(w_packed.device).float() - 127.0).repeat_interleave(32, dim=-1)
    return w * scale[:, :, :K]


torch.musa.set_device(0)
torch.manual_seed(7)
E, K, I, H = 8, 2560, 320, 2560
N13 = 2 * I
M, topk = 4, 3
slots = M * topk
ids = torch.randint(0, E, (slots,), dtype=torch.int32)
tok = torch.arange(M, dtype=torch.int32).repeat_interleave(topk)
wts = torch.rand(slots, dtype=torch.float32)
x = torch.randn(M, K, dtype=torch.bfloat16)

w13 = torch.randint(0, 256, (E, N13, K // 2), dtype=torch.uint8)
s13 = torch.randint(120, 134, (E, N13, K // 32), dtype=torch.uint8)
w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
s2 = torch.randint(120, 134, (E, H, I // 32), dtype=torch.uint8)

dev = "musa"
t = lambda a, dt=None: a.to(dev).to(dt) if dt else a.to(dev)
x_d = t(x)
w13_d, s13_d, w2_d, s2_d = t(w13), t(s13), t(w2), t(s2)
ids_d, wts_d, tok_d = t(ids), t(wts), t(tok)
act = torch.zeros(slots, I, dtype=torch.float32, device=dev)
out = torch.zeros(M, H, dtype=torch.float32, device=dev)
stream = torch.musa.current_stream().musa_stream

rc1 = lib.qfnmx_moe_gu_run(stream, x_d.data_ptr(), w13_d.data_ptr(), s13_d.data_ptr(),
                           ids_d.data_ptr(), tok_d.data_ptr(), act.data_ptr(), K, N13, slots)
rc2 = 0
rc3 = lib.qfnmx_moe_dn_run(stream, act.data_ptr(), w2_d.data_ptr(), s2_d.data_ptr(),
                           ids_d.data_ptr(), wts_d.data_ptr(), out.data_ptr(), I, H, topk, M)
torch.musa.synchronize()
print(f"rc = {rc1},{rc2},{rc3}")

# torch 参考
with torch.no_grad():
    d13 = dequant(w13, s13, N13, K)[ids.long()].to(dev)   # [slots, N13, K]
    x_slot = x_d[tok.long()].float()                      # [slots, K]
    ref_gu = torch.einsum("snk,sk->sn", d13.float(), x_slot)
    g = ref_gu[:, :I]
    u = ref_gu[:, I:]
    ref_act = (g * torch.sigmoid(g)) * u
    d2 = dequant(w2, s2, H, I)[ids.long()].to(dev)        # [slots, H, I]
    per_slot = torch.einsum("shk,sk->sh", d2.float(), ref_act) * wts_d[:, None]  # [slots, H]
    ref_out = per_slot.view(M, topk, H).sum(1)

print(f"act  max|diff| = {(act - ref_act).abs().max().item():.5f}  (量级 {ref_act.abs().max():.3f})")
print(f"out  max|diff| = {(out - ref_out).abs().max().item():.5f}  (量级 {ref_out.abs().max():.3f})  M={M} topk={topk}")


def bench(fn, n=50):
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / n * 1000


t_all = bench(lambda: (
    lib.qfnmx_moe_gu_run(stream, x_d.data_ptr(), w13_d.data_ptr(), s13_d.data_ptr(),
                         ids_d.data_ptr(), tok_d.data_ptr(), act.data_ptr(), K, N13, slots),
    lib.qfnmx_moe_dn_run(stream, act.data_ptr(), w2_d.data_ptr(), s2_d.data_ptr(),
                         ids_d.data_ptr(), wts_d.data_ptr(), out.data_ptr(), I, H, topk, M),
))
bytes_read = slots * (N13 * K // 2 + H * I // 2)
print(f"自研三段合计 {t_all:.1f} µs（读 {bytes_read/1e6:.2f} MB ⇒ {bytes_read/t_all/1e3:.0f} GB/s）")
