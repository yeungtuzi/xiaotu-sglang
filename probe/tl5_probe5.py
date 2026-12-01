import sys
import torch
sys.path.insert(0, "/h/probe")
import mxfp4_gemv_tl as tl4
dev = torch.device("musa", 0)
torch.manual_seed(0)
n, k = 64, 64
packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
scales = torch.randint(125, 129, (n // 32, k // 32), dtype=torch.uint8)
x = torch.randn(1, k).bfloat16()

VT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
# reference: literal double loop, no tensor tricks
ref = torch.zeros(n)
for j in range(n):
    acc = 0.0
    for i in range(k):
        by = int(packed[j, i // 2])
        nib = (by >> (4 * (i % 2))) & 0xF
        s = 2.0 ** (int(scales[j // 32, i // 32]) - 127)
        acc += VT[nib] * s * float(x[0, i])
    ref[j] = acc
got = tl4.mxfp4_gemv_mma(x.to(dev), packed.to(dev), scales.to(dev), bn=64, kb=64, stages=1)[0].float().cpu()
rel = ((got - ref).abs() / ref.abs().max()).max().item()
print(f"n={n} k={k}: rel_max={rel:.3e}")
for j in range(4):
    print(f"  row {j}: got={got[j].item():10.4f} ref={ref[j].item():10.4f}")
