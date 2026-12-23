"""对拍：Triton fp4→bf16 位运算内核 vs torch 参考（逐位相等）。"""
import sys
sys.path.insert(0, "/h/sglang-qsa/python")
import torch
from sglang.srt.layers.moe.qfnmx_fp4_dequant import dequant_fp4_bf16

dev = "musa:0"
torch.manual_seed(0)
R, C = 4608, 5120
packed = torch.randint(0, 256, (R, C // 2), dtype=torch.uint8, device=dev)
scale = torch.randint(120, 136, (R, C // 32), dtype=torch.uint8, device=dev)

out = dequant_fp4_bf16(packed, scale)

LUT = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6],
                   dtype=torch.float32, device=dev)
b = packed.view(torch.uint8)
lo = LUT[(b & 0xF).long()]
hi = LUT[(b >> 4).long()]
ref = torch.stack((lo, hi), dim=-1).view(R, C)
ref = (ref.view(R, -1, 32) * torch.pow(2.0, scale.float() - 127.0).unsqueeze(-1)).view(R, C)

refb = ref.to(torch.bfloat16)
eq = (out.view(torch.int16).long() == refb.view(torch.int16).long())
print("逐位相等比例:", eq.float().mean().item())
print("最大绝对误差:", (out.float() - refb.float()).abs().max().item())
print("PASS" if eq.all().item() else f"FAIL（不等元素 {(~eq).sum().item()}）")

import time
for name, fn in (("triton", lambda: dequant_fp4_bf16(packed, scale)),
                 ("torch", lambda: torch.stack((lo, hi), dim=-1).view(R, C).mul(
                     torch.pow(2.0, scale.float() - 127.0).repeat_interleave(32, dim=-1)).to(torch.bfloat16))):
    fn(); torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    print(f"{name:7s} {(time.perf_counter()-t0)/5*1000:7.2f} ms/专家")
