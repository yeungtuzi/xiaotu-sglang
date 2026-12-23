import sys
import torch
sys.path.insert(0, "/h/probe")
import mxfp4_gemv_tl as tl4
dev = torch.device("musa", 0)
torch.manual_seed(0)
n, k = 128, 512
packed = torch.full((n, k // 2), 0x22, dtype=torch.uint8)   # every weight = 1.0
scales = torch.full((n // 32, k // 32), 127, dtype=torch.uint8)
scales[:, 1] = 128                                          # k block 1 (k=32..63) doubles
x = torch.randn(1, k).bfloat16()
out = tl4.mxfp4_gemv_mma(x.to(dev), packed.to(dev), scales.to(dev), bn=128, kb=64, stages=1)[0].float().cpu()
xf = x[0].float()
want = xf[:32].sum() + 2.0 * xf[32:64].sum() + xf[64:].sum()
print(f"scales: block1=2x -> row0 got={out[0].item():9.3f} want={want.item():9.3f}")
# and per-block isolation: only k-block 1 nonzero in x
x2 = torch.zeros(1, k, dtype=torch.bfloat16); x2[0, 32:64] = xf[32:64]
o2 = tl4.mxfp4_gemv_mma(x2.to(dev), packed.to(dev), scales.to(dev), bn=128, kb=64, stages=1)[0].float().cpu()
print(f"  only k-block1 in x -> got={o2[0].item():9.3f} want={2.0 * xf[32:64].sum().item():9.3f}")
# k-block 2 (k=64..95) with scale 127
x3 = torch.zeros(1, k, dtype=torch.bfloat16); x3[0, 64:96] = xf[64:96]
o3 = tl4.mxfp4_gemv_mma(x3.to(dev), packed.to(dev), scales.to(dev), bn=128, kb=64, stages=1)[0].float().cpu()
print(f"  only k-block2 in x -> got={o3[0].item():9.3f} want={xf[64:96].sum().item():9.3f}")
