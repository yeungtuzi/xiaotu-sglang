import sys, time
import torch
sys.path.insert(0, "/h/sglang-qsa/python")
from sglang.srt.layers.moe import hot_expert_pool as hep
H, I, S = 5120, 2304, 16
dev = torch.device("musa", 0); torch.musa.set_device(0)
g = torch.Generator(device="cpu").manual_seed(0)
w13 = torch.randint(0,256,(S,2*I,H//2),generator=g,dtype=torch.uint8)
w2  = torch.randint(0,256,(S,H,I//2),generator=g,dtype=torch.uint8)
s13 = torch.full((S,2*I,H//32),127,dtype=torch.uint8)
s2  = torch.full((S,H,I//32),127,dtype=torch.uint8)
xp = torch.randn(6,H,generator=g).bfloat16().to(dev)
def bench(mode, P=6, T=1, iters=50):
    pool = hep.LayerHotPool(layer_id=0,num_experts=S,num_slots=S,H=H,I=I,device=dev,
        w13_cpu=w13,w2_cpu=w2,s13_u8_cpu=s13,s2_u8_cpu=s2,
        seed_experts=list(range(S)),seed_prior=1,packed=(mode=="packed"))
    toks=list(range(P)); slots=list(range(P)); wts=[1.0/P]*P
    for _ in range(10):
        out,ev = hep.launch_gpu_hot_experts(pool, xp, toks, slots, wts, T=T); ev.synchronize()
    torch.musa.synchronize(); t0=time.perf_counter()
    for _ in range(iters):
        out,ev = hep.launch_gpu_hot_experts(pool, xp, toks, slots, wts, T=T); ev.synchronize()
    torch.musa.synchronize()
    us=(time.perf_counter()-t0)/iters*1e6
    mb = P*(2*I*H//2 + H*I//2)/1e6 if mode=="packed" else P*(2*I*H + H*I)/1e6
    print(f"{mode:>7} P={P}: {us:7.1f} us/call  {mb/us*1e3:6.0f} GB/s  ({mb:.0f} MB)", flush=True)
    return pool
print(f"H={H} I={I} slots={S}")
bench("packed"); bench("fp8")
