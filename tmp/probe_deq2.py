import sys, time, torch
sys.path.insert(0, "/h")
from qfnmx_dequant_kmajor import dequant_fp4_kmajor

dev = torch.device("musa")
R, C = 4608, 5120
torch.manual_seed(0)
packed = torch.randint(0, 256, (R, C // 2), dtype=torch.uint8, device=dev)
scale = torch.full((R, C // 32), 127, dtype=torch.uint8, device=dev)
out = torch.empty((C, R), dtype=torch.bfloat16, device=dev)

def bench(fn, reps=8):
    for _ in range(3): fn()
    torch.musa.synchronize(); ts=[]
    for _ in range(reps):
        t=time.perf_counter(); fn(); torch.musa.synchronize(); ts.append(time.perf_counter()-t)
    return sorted(ts)[len(ts)//2]
for BR, BC in ((256,32),(512,32),(256,64),(512,64),(1024,32),(128,64)):
    try:
        t=bench(lambda: dequant_fp4_kmajor(packed, scale, out, BR=BR, BC=BC))
        gb=(packed.numel()+scale.numel()+out.numel()*2)/1e9
        print(f"BR={BR} BC={BC} {t*1e3:.2f} ms {gb/t:.0f} GB/s", flush=True)
    except Exception as e:
        print(f"BR={BR} BC={BC} FAIL {str(e)[:70]}", flush=True)
