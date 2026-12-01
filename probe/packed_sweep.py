import sys, time
import torch
sys.path.insert(0, "/h/sglang-qsa/python")
from sglang.srt.layers.moe import hot_expert_pool as hep
H, I, S = 5120, 2304, 16
dev = torch.device("musa", 0); torch.musa.set_device(0)
g = torch.Generator(device="cpu").manual_seed(0)
N1, K1 = 2*I, H          # w13: (4608, 5120)
N2, K2 = H, I            # w2 : (5120, 2304)
w13 = torch.randint(0,256,(S,N1,K1//2),generator=g,dtype=torch.uint8).to(dev)
w2  = torch.randint(0,256,(S,N2,K2//2),generator=g,dtype=torch.uint8).to(dev)
s13 = torch.full((S,N1,K1//32),127,dtype=torch.uint8,device=dev)
s2  = torch.full((S,N2,K2//32),127,dtype=torch.uint8,device=dev)
P = 6
x = torch.randn(P,H,generator=g).bfloat16().to(dev)
eidx = torch.arange(P, device=dev, dtype=torch.int64)
def wall(fn, iters=30):
    for _ in range(5): fn()
    torch.musa.synchronize(); t0=time.perf_counter()
    for _ in range(iters): fn()
    torch.musa.synchronize(); return (time.perf_counter()-t0)/iters*1e6
mb = P*(N1*K1//2 + N2*K2//2)/1e6
print(f"packed bytes per call: {mb:.0f} MB; P={P}")
print(f"{'BM':>4}{'MB':>5}{'warps':>6}{'us':>9}{'GB/s':>8}")
best=None
for BM in (16,32,64):
  for MB in (128,256):
    for W in (4,8):
      try:
        f = lambda: (hep.packed_gemv(w13.view(S*N1,K1//2), s13.view(S*N1,K1//32), x, eidx, N1, K1, BM=BM, MB=MB),
                     hep.packed_gemv(w2.view(S*N2,K2//2), s2.view(S*N2,K2//32), x, eidx, N2, K2, BM=BM, MB=MB))
        us = wall(f)
      except Exception as e:
        print(f"{BM:>4}{MB:>5}{W:>6}  ERR {type(e).__name__}: {str(e)[:40]}"); continue
      gbs = mb/us*1e3
      print(f"{BM:>4}{MB:>5}{W:>6}{us:>9.1f}{gbs:>8.0f}", flush=True)
      if best is None or us<best[0]: best=(us,BM,MB,W)
print("best:", best)
