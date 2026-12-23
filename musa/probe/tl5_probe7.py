import sys
import torch
sys.path.insert(0, "/h/probe")
import mxfp4_gemv_tl as tl4
dev = torch.device("musa", 0)
torch.manual_seed(0)
VT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
def lit_ref(packed, scales, x, j):
    k = x.shape[1]
    acc = 0.0
    for i in range(k):
        by = int(packed[j, i // 2]); nib = (by >> (4 * (i % 2))) & 0xF
        acc += VT[nib] * (2.0 ** (int(scales[j // 32, i // 32]) - 127)) * float(x[0, i])
    return acc
for (n, k, bn, kb) in [(128, 512, 64, 64), (128, 512, 128, 64), (64, 512, 64, 64)]:
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
    scales = torch.randint(125, 129, (n // 32, k // 32), dtype=torch.uint8)
    x = torch.randn(1, k).bfloat16()
    got = tl4.mxfp4_gemv_mma(x.to(dev), packed.to(dev), scales.to(dev), bn=bn, kb=kb, stages=1)[0].float().cpu()
    rows = [0, 1, bn - 1] + ([bn] if n > bn else [])
    errs = [abs(got[j].item() - lit_ref(packed, scales, x, j)) / max(abs(lit_ref(packed, scales, x, j)), 1e-6) for j in rows]
    print(f"n={n} k={k} bn={bn} kb={kb}: rows={rows} rel={['%.1e' % e for e in errs]}")
