import sys
import torch
sys.path.insert(0, "/h/probe")
import mxfp4_gemv_tl as tl4
dev = torch.device("musa", 0)
torch.manual_seed(0)
n, k = 128, 512
packed = torch.full((n, k // 2), 0x22, dtype=torch.uint8)
scales = torch.full((n // 32, k // 32), 127, dtype=torch.uint8)
x = torch.randn(1, k).bfloat16()
out = tl4.mxfp4_gemv_mma(x.to(dev), packed.to(dev), scales.to(dev), bn=128, kb=64, stages=1)[0].float().cpu()
s = x[0].float().sum().item()
bad = [(j, round(out[j].item(), 2)) for j in range(n) if abs(out[j].item() - s) > 0.05 * abs(s)]
print(f"uniform-weights: want {s:.3f} for every row; bad rows: {len(bad)} of {n}")
print("  first bad:", bad[:6])
print("  row 0,1,2,31,32,33:", [round(out[j].item(), 2) for j in (0, 1, 2, 31, 32, 33)])
# now single-hot into row 5 only (row varies), k=34
p2 = torch.zeros(n, k // 2, dtype=torch.uint8)
kpos = 34
idx = kpos // 2
p2[:, idx] = 0x20  # hi nibble code 2 -> 1.0 at odd k (k=35); lo nibble 0
p2[5, idx] = 0x02  # row 5 : lo nibble code 2 -> 1.0 at k=34
x2 = torch.zeros(1, k, dtype=torch.bfloat16)
x2[0, 34] = 1.0
o2 = tl4.mxfp4_gemv_mma(x2.to(dev), p2.to(dev), scales.to(dev), bn=128, kb=64, stages=1)[0].float().cpu()
print("  single-hot k=34 -> rows with 1.0:", [j for j in range(n) if abs(o2[j].item() - 1.0) < 1e-3][:8],
      " rows with 0:", [j for j in range(n) if abs(o2[j].item()) < 1e-3][:8])
