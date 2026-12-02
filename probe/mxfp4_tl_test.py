import sys, time
import torch
sys.path.insert(0, "/h/sglang-qsa/python"); sys.path.insert(0, "/h/probe")
import mxfp4_gemv_tl as tl4

def deq_ref(packed, scales):  # [B,N,K/2] uint8, [B,N/32,K/32] uint8 -> [B,N,K] float32
    b, n, kb = packed.shape
    k = kb * 2
    vt = torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6., 0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.], dtype=torch.float32)
    by = packed.to(torch.long)
    lo = vt[(by & 15)]; hi = vt[(by >> 4) & 15]
    w = torch.stack([lo, hi], dim=-1).reshape(b, n, k)
    sc = torch.exp2(scales.to(torch.float32) - 127.0).repeat_interleave(32, dim=1).repeat_interleave(32, dim=2)
    return w * sc[:, :, :k]

dev = torch.device("musa", 0); torch.musa.set_device(0)
g = torch.Generator(device="cpu").manual_seed(0)
N1, K1 = 2 * 2304, 5120
P = 6
torch.manual_seed(0)
packed = torch.randint(0, 256, (P, N1, K1 // 2), generator=g, dtype=torch.uint8).to(dev)
scales = torch.full((P, N1 // 32, K1 // 32), 127, dtype=torch.uint8, device=dev)
x = torch.randn(1, K1, generator=g).bfloat16().to(dev)
w_ref = deq_ref(packed.cpu(), scales.cpu())[:, :, :K1]
ref = torch.einsum("bnk,k->bn", w_ref.to(torch.float32), x[0].float().cpu())
out = tl4.mxfp4_gemv_batched(x, packed, scales)
wv = out[:, 0].float().cpu()
rel = (wv - ref).abs() / ref.abs().clamp_min(1e-6)
print(f"rel_err max={rel.max():.3e} L2={(wv-ref).norm()/ref.norm():.3e} |ref|max={ref.abs().max():.1f}")
assert rel.max() < 5e-2, "rel_err too large"
def wall(fn, iters=30):
    for _ in range(5): fn()
    torch.musa.synchronize(); t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.musa.synchronize(); return (time.perf_counter() - t0) / iters * 1e6
N2, K2 = 5120, 2304
p2 = torch.randint(0, 256, (P, N2, K2 // 2), generator=g, dtype=torch.uint8).to(dev)
s2 = torch.full((P, N2 // 32, K2 // 32), 127, dtype=torch.uint8, device=dev)
x2 = torch.randn(1, K2, generator=g).bfloat16().to(dev)
us1 = wall(lambda: tl4.mxfp4_gemv_batched(x, packed, scales))
us2 = wall(lambda: tl4.mxfp4_gemv_batched(x2, p2, s2))
mb = P * (N1 * K1 // 2 + N2 * K2 // 2 + N1 * K1 // 32 + N2 * K2 // 32) / 1e6
tot = us1 + us2
print(f"w13 {us1:.1f} us | w2 {us2:.1f} us | total {tot:.1f} us = {mb/tot*1e3:.0f} GB/s ({mb:.0f} MB)")
print(f"vs fp8 slots 421.9 us => {421.9/tot:.2f}x ; vs triton E 553.3 us => {553.3/tot:.2f}x")
