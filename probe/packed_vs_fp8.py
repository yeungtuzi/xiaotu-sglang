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
_VT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)


def ref_out(pool, mode, xp, P=6):
    # fp64-free reference: dequant in torch and do a plain matmul, no kernel involved
    H, I, S = pool.H, pool.I, pool.E
    if mode == "packed":
        w13 = torch.empty((P, 2 * I, H), dtype=torch.float32)
        w2 = torch.empty((P, H, I), dtype=torch.float32)
        for t in range(P):
            b13 = pool.w13_cpu[t].to(torch.int64)
            s13 = torch.exp2(pool.s13_cpu[t].float() - 127.0)
            sc13 = s13.repeat_interleave(16, 1)   # one scale per byte (= per 2 k)
            lo13 = _VT[b13 & 0xF].reshape(2 * I, H // 2) * sc13
            hi13 = _VT[b13 >> 4].reshape(2 * I, H // 2) * sc13
            w13[t, :, 0::2] = lo13
            w13[t, :, 1::2] = hi13
            b2 = pool.w2_cpu[t].to(torch.int64)
            s2 = torch.exp2(pool.s2_cpu[t].float() - 127.0)
            sc2 = s2.repeat_interleave(16, 1)
            lo2 = _VT[b2 & 0xF].reshape(H, I // 2) * sc2
            hi2 = _VT[b2 >> 4].reshape(H, I // 2) * sc2
            w2[t, :, 0::2] = lo2
            w2[t, :, 1::2] = hi2
        globals()["_GU_REF"] = torch.stack([xp[:P].float().cpu()[t] @ w13[t].T for t in range(P)])
        x_cpu = xp[:P].float().cpu()
        gu = torch.einsum("ph,tnh->ptn", x_cpu, w13)      # (P, P? no) keep per-token
        gu = torch.stack([x_cpu[t] @ w13[t].T for t in range(P)])
        gate = torch.nn.functional.silu(gu[:, :I])
        act = gate * gu[:, I:]
        return (torch.stack([act[t] @ w2[t].T for t in range(P)]), w13, w2)
    return None


def diag(pool, xp, P=6):
    eidx = torch.arange(P, device=xp.device, dtype=torch.int64)
    print("  diag w13_packed absmax", pool.w13_packed.abs().max().item(),
          "s13 absmax", pool.s13.abs().max().item(), flush=True)
    gu = hep.packed_gemv(pool.w13_packed, pool.s13, xp[:P], eidx, 2 * pool.I, pool.H)
    g, u = gu[:, :pool.I], gu[:, pool.I:]
    LIM = 10.0  # swiglu_limit, as the pool path applies it
    g = torch.clamp(g, -LIM, LIM)
    u = torch.clamp(u, -LIM, LIM)
    act = (g * torch.sigmoid(g)) * u
    dn = hep.packed_gemv(pool.w2_packed, pool.s2, act, eidx, pool.H, pool.I)
    ref_out(pool, "packed", xp, P)
    _gu_ref = globals()["_GU_REF"]
    print("  diag gu vs w13-ref: rel_L2=%.2e rel_max=%.2e" % (
        ((gu.float().cpu() - _gu_ref).norm() / _gu_ref.norm()).item(),
        ((gu.float().cpu() - _gu_ref).abs() / _gu_ref.abs().max()).max().item()), flush=True)
    print("  diag gu absmax", gu.abs().max().item(), "act", act.abs().max().item(),
          "dn", dn.abs().max().item(), flush=True)


def bench(mode, P=6, T=None, iters=50):
    T = P if T is None else T   # one pair per token: token ids must stay < T
    pool = hep.LayerHotPool(layer_id=0,num_experts=S,num_slots=S,H=H,I=I,device=dev,
        w13_cpu=w13,w2_cpu=w2,s13_u8_cpu=s13,s2_u8_cpu=s2,
        seed_experts=list(range(S)),seed_prior=1,packed=(mode=="packed"))
    if mode == "packed":
        diag(pool, xp, P)
    toks=list(range(P)); slots=list(range(P)); wts=[1.0]*P
    for _ in range(10):
        out,ev = hep.launch_gpu_hot_experts(pool, xp, toks, slots, wts, T=T); ev.synchronize()
    torch.musa.synchronize(); t0=time.perf_counter()
    for _ in range(iters):
        out,ev = hep.launch_gpu_hot_experts(pool, xp, toks, slots, wts, T=T); ev.synchronize()
    torch.musa.synchronize()
    us=(time.perf_counter()-t0)/iters*1e6
    mb = P*(2*I*H//2 + H*I//2)/1e6 if mode=="packed" else P*(2*I*H + H*I)/1e6
    out, ev = hep.launch_gpu_hot_experts(pool, xp, toks, slots, wts, T=T)
    ev.synchronize(); torch.musa.synchronize()
    got = out[0].float().cpu()
    if mode == "packed":
        gu_ref, _w13, _w2 = ref_out(pool, mode, xp, P)
        g = (got - gu_ref).abs()
        rel_l2 = (g.norm() / gu_ref.norm()).item()
        rel_max = (g / gu_ref.abs().max()).max().item()
        ok = "OK" if rel_l2 < 3e-2 else "FAIL"
        print(f"   numerics: rel_L2={rel_l2:.2e} rel_max={rel_max:.2e} {ok}", flush=True)
    print(f"  diag out absmax {got.abs().max().item():.3f}", flush=True)
    print(f"{mode:>7} P={P}: {us:7.1f} us/call  {mb/us*1e3:6.0f} GB/s  ({mb:.0f} MB)", flush=True)
    return pool
print(f"H={H} I={I} slots={S}")
bench("packed"); bench("fp8")
