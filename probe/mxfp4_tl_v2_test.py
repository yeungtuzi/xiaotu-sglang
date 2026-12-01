import sys, time
import torch
sys.path.insert(0, "/h/probe")
import mxfp4_gemv_tl as tl4

dev = torch.device("musa", 0)
torch.musa.set_device(0)
VT = torch.tensor([0,0.5,1,1.5,2,3,4,6,0,-0.5,-1,-1.5,-2,-3,-4,-6], dtype=torch.float32)

def ref_of(packed, scales, x):
    b, n, _ = packed.shape
    k = x.shape[1]
    by = packed.to(torch.long)
    lo = VT[(by & 15)].unsqueeze(2)
    hi = VT[((by >> 4) & 15)].unsqueeze(2)
    w = torch.stack([lo, hi], dim=3).reshape(b, n, k)
    sc = torch.exp2(scales.float() - 127.0).repeat_interleave(32, 1).repeat_interleave(32, 2)
    return torch.einsum("bnk,bk->bn", w * sc, x.float().cpu())

def check(n, k, b=1):
    torch.manual_seed(0)
    packed = torch.randint(0, 256, (b, n, k // 2), dtype=torch.uint8)
    scales = torch.randint(120, 133, (b, n // 32, k // 32), dtype=torch.uint8)
    x = torch.randn(1, k).bfloat16().repeat(b, 1)
    pt, s = tl4.prepare(packed.to(dev), scales.to(dev))
    out = tl4.mxfp4_gemv_batched(x.to(dev), pt, s).float().cpu()
    ref = ref_of(packed, scales, x)
    err = (out - ref).abs() / ref.abs().max()
    print(f"n={n:5d} k={k:5d} b={b}: rel_max={err.max():.2e} rel_L2={err.norm()/ref.norm():.2e} |ref|max={ref.abs().max():.0f}", flush=True)
    return err.max() < 2e-2

ok = all([check(128, 512, 1), check(128, 512, 6), check(4608, 5120, 1), check(5120, 2304, 6)])
print("NUMERICS", "PASS" if ok else "FAIL", flush=True)

# perf: 6 experts, both ds41f routed shapes
def bench(n, k, b=6, iters=20):
    torch.manual_seed(0)
    packed = torch.randint(0, 256, (b, n, k // 2), dtype=torch.uint8)
    scales = torch.full((b, n // 32, k // 32), 127, dtype=torch.uint8)
    x = torch.randn(1, k).bfloat16().repeat(b, 1).to(dev)
    pt, s = tl4.prepare(packed.to(dev), scales.to(dev))
    for _ in range(5): tl4.mxfp4_gemv_batched(x, pt, s)
    torch.musa.synchronize(); t0 = time.perf_counter()
    for _ in range(iters): tl4.mxfp4_gemv_batched(x, pt, s)
    torch.musa.synchronize(); us = (time.perf_counter() - t0) / iters * 1e6
    mb = b * (n * k // 2) / 1e6
    print(f"BENCH n={n} k={k} b={b}: {us:7.1f} us  {mb:.0f} MB  {mb/us*1e3:6.0f} GB/s", flush=True)
    return us

t13 = bench(4608, 5120)
t2 = bench(5120, 2304)
print(f"per-layer (w13+w2, 6 experts): {t13+t2:.1f} us  vs fp8 slot 421.9 us vs triton-packed 553.3 us", flush=True)
