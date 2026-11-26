import sys, time, torch
sys.path.insert(0, "/h")
import qfnmx_fused_moe as F

dev = torch.device("musa")
T, E, H, I = 8192, 384, 5120, 2304
torch.manual_seed(0)
w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
s13 = torch.full((E, 2 * I, H // 32), 127, dtype=torch.uint8, device=dev)
s2 = torch.full((E, H, I // 32), 127, dtype=torch.uint8, device=dev)
x = (torch.randn(T, H, device=dev) * 0.05).to(torch.bfloat16)
ids = torch.randint(0, E, (T, 6), dtype=torch.int32, device=dev)
wts = torch.softmax(torch.randn(T, 6, device=dev), dim=-1)
out = torch.zeros((T, H), dtype=torch.bfloat16, device=dev)

for BM in (64, 128, 256):
    for BN in (64, 128):
        for BH in (64, 128):
            tag = f"BM{BM}/BN{BN}/BH{BH}/W8"
            try:
                F.fused_moe_layer(x, ids, wts, w13, s13, w2, s2, out=out, H=H, I=I, E=E,
                                  BM=BM, BN=BN, BH=BH, num_warps=8)
                torch.musa.synchronize()
                t0 = time.perf_counter()
                F.fused_moe_layer(x, ids, wts, w13, s13, w2, s2, out=out, H=H, I=I, E=E,
                                  BM=BM, BN=BN, BH=BH, num_warps=8)
                torch.musa.synchronize()
                dt = time.perf_counter() - t0
                print(f"{tag:22s} {dt*1000:8.1f} ms/layer  => {T/(dt*40):.0f} tok/s", flush=True)
            except Exception as e:
                print(f"{tag:22s} FAIL {type(e).__name__}: {str(e)[:80]}", flush=True)
