import sys, time, torch
sys.path.insert(0, "/h")
from qfnmx_dequant_kmajor import dequant_fp4_kmajor

dev = torch.device("musa")
R, C = 4608, 5120
torch.manual_seed(0)
packed = torch.randint(0, 256, (R, C // 2), dtype=torch.uint8, device=dev)
scale = torch.full((R, C // 32), 127, dtype=torch.uint8, device=dev)
out = dequant_fp4_kmajor(packed, scale)
torch.musa.synchronize()

# reference (same math as _materialize/dequant_fp4)
LUT = torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.,0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.], device=dev)
b = packed
lo = LUT[(b & 0x0F).long()]
hi = LUT[(b >> 4).long()]
ref = torch.empty(R, C, dtype=torch.float32, device=dev)
ref[:, 0::2] = lo
ref[:, 1::2] = hi
ref = (ref.view(R, C // 32, 32) * torch.exp2(scale.float() - 127).unsqueeze(-1)).view(R, C).to(torch.bfloat16)
err = (out.t().contiguous().float() - ref.float()).abs().max().item()
print("maxerr", err, "shape", tuple(out.shape), flush=True)

def bench(fn, reps=10):
    for _ in range(3): fn()
    torch.musa.synchronize(); ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); torch.musa.synchronize(); ts.append(time.perf_counter() - t)
    return sorted(ts)[len(ts)//2]

for BR, BC in ((64,128),(128,128),(64,256),(128,256)):
    try:
        t = bench(lambda: dequant_fp4_kmajor(packed, scale, out, BR=BR, BC=BC))
        gb = (packed.numel() + scale.numel() + out.numel()*2) / 1e9
        print(f"BR={BR} BC={BC} {t*1e3:.2f} ms  {gb/t:.0f} GB/s", flush=True)
    except Exception as e:
        print(f"BR={BR} BC={BC} FAIL {type(e).__name__}: {str(e)[:80]}", flush=True)
