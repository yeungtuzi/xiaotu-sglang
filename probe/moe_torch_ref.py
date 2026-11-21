"""MXFP4 MoE：kernel 输出 vs torch 反量化参考。"""
import sys

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.kernels.ops.moe.qfnmx_moe_prefill import moe_prefill  # noqa: E402

dev = "musa"
torch.manual_seed(0)
E, H, I = 64, 256, 64          # 小规模便于 torch 参考
T, TOPK = 16, 4

# E2M1 表（fp4）
FP4 = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=dev)


def dequant(w_packed, scales):
    """w_packed: [..., K/2] uint8; scales: [..., K/32] uint8(e8m0) → 反量化到 [..., K]"""
    lo = w_packed & 0x0F
    hi = (w_packed >> 4) & 0x0F
    vals = torch.empty(w_packed.shape[:-1] + (w_packed.shape[-1] * 2,), device=dev,
                       dtype=torch.float32)
    vals[..., 0::2] = FP4[(lo & 0x7).long()] * torch.where(lo >= 8, -1.0, 1.0)
    vals[..., 1::2] = FP4[(hi & 0x7).long()] * torch.where(hi >= 8, -1.0, 1.0)
    sc = torch.pow(2.0, scales.float() - 127.0).repeat_interleave(32, dim=-1)
    return vals * sc


w13 = torch.randint(0, 256, (E, 2 * I, H // 2), device=dev, dtype=torch.uint8)
s13 = torch.full((E, 2 * I, H // 32), 127, device=dev, dtype=torch.uint8)
w2 = torch.randint(0, 256, (E, H, I // 2), device=dev, dtype=torch.uint8)
s2 = torch.full((E, H, I // 32), 127, device=dev, dtype=torch.uint8)
x = (torch.randn(T, H, device=dev) * 0.2).to(torch.bfloat16)
ids = torch.randint(0, E, (T, TOPK), device=dev, dtype=torch.int32)
wts = torch.softmax(torch.randn(T, TOPK, device=dev), -1).float()

got = moe_prefill(x, wts, ids, w13, s13, w2, s2, E)

# torch 参考
d13 = dequant(w13, s13)     # [E, 2I, H]
d2 = dequant(w2, s2)        # [E, H, I]
acc = torch.zeros(T, H, device=dev, dtype=torch.float32)
xf = x.float()
for t in range(T):
    for j in range(TOPK):
        e = int(ids[t, j])
        gate_up = d13[e] @ xf[t]                  # [2I]
        act = torch.nn.functional.silu(gate_up[:I]) * gate_up[I:]
        acc[t] += wts[t, j] * (d2[e] @ act)
a = got.float()
rel = float((a - acc).abs().max() / acc.abs().max())
print(f"T={T} rel={rel:.3e} {'OK ✅' if rel < 5e-2 else 'XX 错 ❌'}")
print(f"got[0,:4]={a[0, :4].tolist()}")
print(f"ref[0,:4]={acc[0, :4].tolist()}")
