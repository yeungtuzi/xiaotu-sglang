import sys
import torch
sys.path.insert(0, "/h/probe")
from mxfp4_tl_mma_test import ref_of
torch.manual_seed(0)
n, k = 64, 64
packed = torch.randint(0, 256, (1, n, k // 2), dtype=torch.uint8)
scales = torch.randint(125, 129, (1, n // 32, k // 32), dtype=torch.uint8)
x = torch.randn(1, k).bfloat16()
VT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
lit = torch.zeros(n)
for j in range(n):
    acc = 0.0
    for i in range(k):
        by = int(packed[0, j, i // 2])
        nib = (by >> (4 * (i % 2))) & 0xF
        s = 2.0 ** (int(scales[0, j // 32, i // 32]) - 127)
        acc += VT[nib] * s * float(x[0, i])
    lit[j] = acc
r = ref_of(packed, scales, x)[0]
print("tensor-ref vs literal-ref rel:", ((r - lit).abs() / lit.abs().max()).max().item())
print("  tensor-ref row0:", round(r[0].item(), 4), " literal row0:", round(lit[0].item(), 4))
