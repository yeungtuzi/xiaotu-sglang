"""测 qfnmx_moe_prefill：与已验证的 decode_moe_mxfp4 对比（同语义）。"""
import torch

from sglang.kernels.ops.moe.decode_moe_mxfp4 import decode_moe_mxfp4
from sglang.kernels.ops.moe.qfnmx_moe_prefill import moe_prefill

dev = "musa"
E, H, I = 512, 2560, 320
T, TOPK = 600, 10
torch.manual_seed(0)
w13 = torch.randint(0, 256, (E, 2 * I, H // 2), device=dev, dtype=torch.uint8)
s13 = torch.full((E, 2 * I, H // 32), 127, device=dev, dtype=torch.uint8)
w2 = torch.randint(0, 256, (E, H, I // 2), device=dev, dtype=torch.uint8)
s2 = torch.full((E, H, I // 32), 127, device=dev, dtype=torch.uint8)
x = (torch.randn(T, H, device=dev) * 0.1).to(torch.bfloat16)
ids = torch.randint(0, E, (T, TOPK), device=dev, dtype=torch.int32)
wts = torch.softmax(torch.randn(T, TOPK, device=dev), -1).float()

ref = decode_moe_mxfp4(x, ids, wts, w13, s13, w2, s2)
got = moe_prefill(x, wts, ids, w13, s13, w2, s2, E)

a, b = got.float(), ref.float()
rel = (a - b).abs().max() / b.abs().max()
print(f"T={T} rel_err={rel:.3e}  got[0,0]={float(a[0,0]):.4f} ref[0,0]={float(b[0,0]):.4f}", flush=True)

import time
for _ in range(2):
    moe_prefill(x, wts, ids, w13, s13, w2, s2, E)
torch.musa.synchronize()
t0 = time.perf_counter()
R = 10
for _ in range(R):
    moe_prefill(x, wts, ids, w13, s13, w2, s2, E)
torch.musa.synchronize()
print(f"moe_prefill T={T}: {(time.perf_counter()-t0)/R*1e3:.2f} ms", flush=True)
