import sys
import torch
sys.path.insert(0, "/h/probe")
import mxfp4_gemv_tl as tl4
dev = torch.device("musa", 0)
torch.manual_seed(0)
n, k = 128, 512
# all weights = 1.0 (nibble code 2) so out[j] must equal sum(x)
packed = torch.full((n, k // 2), 0x22, dtype=torch.uint8)
scales = torch.full((n // 32, k // 32), 127, dtype=torch.uint8)
x = torch.randn(1, k).bfloat16()
out = tl4.mxfp4_gemv_mma(x.to(dev), packed.to(dev), scales.to(dev), bn=128, kb=64, stages=1)
got = out[0, :8].float().cpu()
want = torch.full((8,), x[0].float().sum().item())
print("sum(x) + noise test:")
print("  got ", [round(v, 2) for v in got.tolist()])
print("  want", [round(v, 2) for v in want.tolist()])
# per-chunk contributions: zero out later chunks to see whether accumulation is complete
for frac in (1, 2, 4, 8):
    p2 = packed.clone()
    p2[:, (k // 2) // frac:] = 0x00  # codes 0 -> weight 0
    o = tl4.mxfp4_gemv_mma(x.to(dev), p2.to(dev), scales.to(dev), bn=128, kb=64, stages=1)
    part = x[0, : (k // frac)].float().sum().item()
    print(f"  first 1/{frac} of k: got={o[0,0].item():9.3f} want={part:9.3f}")
