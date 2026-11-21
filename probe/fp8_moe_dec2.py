"""decode MoE：gate_up 走 fp8 单次 _scaled_mm，down 走 bf16 bmm（各 1 次调用）。"""
import time, torch, importlib.util
d = "musa:0"
spec = importlib.util.spec_from_file_location("fe", "/home/mccuseradmin/s5000/probe/fp8_expand.py")
fe = importlib.util.module_from_spec(spec); spec.loader.exec_module(fe)
lut = fe.build_lut(d)

E, H, I, TOPK = 512, 2560, 640, 10
w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=d)
s13 = torch.randint(127 - 9, 127 - 4 + 1, (E, 2 * I, H // 32), dtype=torch.uint8, device=d)
w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=d)
s2 = torch.randint(127 - 9, 127 - 4 + 1, (E, H, I // 32), dtype=torch.uint8, device=d)
x = torch.randn(1, H, device=d, dtype=torch.bfloat16)
tw = torch.rand(1, TOPK, device=d); ti = torch.randint(0, E, (1, TOPK), dtype=torch.int32, device=d)
lutv = torch.tensor([0., .5, 1, 1.5, 2, 3, 4, 6, 0., -.5, -1, -1.5, -2, -3, -4, -6], device=d)

def deq_bf16(p, s):
    e, n, kh = p.shape; k = kh * 2
    nib = torch.stack([(p & 0xF).long(), (p >> 4).long()], -1).reshape(e, n, k)
    return (lutv[nib] * torch.exp2(s.float().reshape(e, n, k // 32) - 127.0).repeat_interleave(32, -1)).to(torch.bfloat16)

def moe_fp8(x, tw, ti):
    used = torch.unique(ti[0]); n = used.numel()
    w13e = fe.expand(w13[used], s13[used], lut).reshape(n * 2 * I, H)     # [n*2I, H] fp8
    w2e = deq_bf16(w2[used], s2[used])                                    # [n, H, I] bf16
    xs = (x.abs().max() / 448.0).clamp_min(1e-6)
    x8 = (x / xs).to(torch.float8_e4m3fn)
    one = torch.tensor(1.0, device=d)
    h = torch._scaled_mm(x8, w13e.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16) * xs  # [1, n*2I]
    h = h.view(n, 2 * I)
    g = h[:, 0::2]; u = h[:, 1::2]
    act = torch.nn.functional.silu(g) * u                                  # [n, I]
    as_ = (act.abs().max() / 448.0).clamp_min(1e-6)
    a8 = (act / as_).to(torch.float8_e4m3fn)
    a16 = (a8.to(torch.bfloat16) * as_)                                  # fp8 量化后回 bf16
    ys = torch.bmm(a16.unsqueeze(1), w2e.transpose(1, 2)).squeeze(1)      # [n, H] bf16
    w = torch.stack([tw[0][ti[0] == e].sum() for e in used])
    return (ys.float() * w[:, None]).sum(0).to(torch.bfloat16)

def ref_moe(x, tw, ti):
    out = torch.zeros(1, H, device=d, dtype=torch.float32)
    for e in torch.unique(ti[0]).tolist():
        m = ti[0] == e; w = tw[0][m].sum()
        d13 = deq_bf16(w13[e:e+1], s13[e:e+1])[0]; d2 = deq_bf16(w2[e:e+1], s2[e:e+1])[0]
        h = x.float() @ d13.t().float()
        a = torch.nn.functional.silu(h[:, 0::2]) * h[:, 1::2]
        out += w * (a @ d2.t().float())
    return out.to(torch.bfloat16)

o1 = moe_fp8(x, tw, ti); torch.musa.synchronize()
o2 = ref_moe(x, tw, ti); torch.musa.synchronize()
rel = ((o1.float() - o2.float()).abs() / o2.float().abs().clamp_min(1e-3)).mean().item()
print(f"相对误差(均值)={rel:.4f}", flush=True)
for _ in range(5): moe_fp8(x, tw, ti)
torch.musa.synchronize()
n_ = 20; t0 = time.perf_counter()
for _ in range(n_): moe_fp8(x, tw, ti)
torch.musa.synchronize()
ms = (time.perf_counter() - t0) / n_ * 1e3
print(f"fp8 decode MoE: {ms:.3f} ms/层 ⇒ 48 层 {ms*48:.1f} ms/步", flush=True)
