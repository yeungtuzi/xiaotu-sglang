import sys
import torch
sys.path.insert(0, "/h/probe")
import mxfp4_gemv_tl as tl4
dev = torch.device("musa", 0)
n, k = 64, 128
packed = torch.zeros(n, k // 2, dtype=torch.uint8)
scales = torch.full((n // 32, k // 32), 127, dtype=torch.uint8)
def one(code, kpos, sign=0):
    packed.zero_()
    idx = kpos // 2
    nib = code | (sign << 3)
    b = packed[0, idx].item()
    packed[0, idx] = (b & 0xF0) | nib if (kpos % 2 == 0) else (b & 0x0F) | (nib << 4)
    x = torch.zeros(1, k, dtype=torch.bfloat16); x[0, kpos] = 1.0
    out = tl4.mxfp4_gemv_mma(x.to(dev), packed.to(dev), scales.to(dev), bn=64, kb=64)
    return out[0, 0].item()
VT = {0: 0.0, 1: 0.5, 2: 1.0, 3: 1.5, 4: 2.0, 5: 3.0, 6: 4.0, 7: 6.0}
for code in (2, 3, 0x21 & 0xF, 7):
    for kpos in (0, 2, 34, 66):
        got = one(code, kpos)
        print(f"code={code:2d} kpos={kpos:3d}: got={got:8.3f} want={VT[code]:8.3f} "
              f"{'OK' if abs(got - VT[code]) < 1e-3 else 'BAD'}")
