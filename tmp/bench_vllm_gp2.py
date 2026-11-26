import sys, time, torch
sys.path.insert(0, "/h")
import gp

dev = torch.device("musa")
E, H, I = 384, 5120, 2304
torch.manual_seed(0)
w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
s13 = torch.full((E, 2 * I, H // 32), 127, dtype=torch.uint8, device=dev)
w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
s2 = torch.full((E, H, I // 32), 127, dtype=torch.uint8, device=dev)
km = {
    id(w13): w13.transpose(1, 2).contiguous(),
    id(s13): s13.transpose(1, 2).contiguous(),
    id(w2): w2.transpose(1, 2).contiguous(),
    id(s2): s2.transpose(1, 2).contiguous(),
}
torch.musa.synchronize()
_orig = gp._kmajor_bytes
gp._kmajor_bytes = lambda t, dst=None: km[id(t)] if id(t) in km else _orig(t, dst)

for T in (2048, 8192):
    x = (torch.randn(T, H, device=dev) * 0.05).to(torch.bfloat16)
    idx = torch.randint(0, E, (T, 6), dtype=torch.int32, device=dev)
    wts = torch.softmax(torch.randn(T, 6, device=dev), dim=-1)
    out = torch.zeros((T, H), dtype=torch.bfloat16, device=dev)
    gp.gpu_moe_layer(x, idx, wts, w13, s13, w2, s2, H=H, I=I, K=6, device=x.device, out=out)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    gp.gpu_moe_layer(x, idx, wts, w13, s13, w2, s2, H=H, I=I, K=6, device=x.device, out=out)
    torch.musa.synchronize()
    dt = time.perf_counter() - t0
    print(f"T={T} {dt*1000:.1f} ms/layer => {T/(dt*40):.0f} tok/s (MoE-only bound)", flush=True)
