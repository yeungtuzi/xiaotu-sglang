"""decode MoE on fp8：展开激活专家 → fp8 GEMM。测时 + 与 bf16 参考对拍。"""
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
tw = torch.rand(1, TOPK, device=d)
ti = torch.randint(0, E, (1, TOPK), dtype=torch.int32, device=d)


def moe_fp8(x, tw, ti):
    used = torch.unique(ti[0])
    n = used.numel()
    w13e = fe.expand(w13[used], s13[used], lut)          # [n, 2I, H] fp8
    w2e = fe.expand(w2[used], s2[used], lut)             # [n, H, I] fp8
    xs = x.float().abs().max().clamp_min(1e-6) / 448.0
    x8 = (x.float() / xs).to(torch.float8_e4m3fn)        # [1, H]
    h = torch.mm(x8, w13e.transpose(1, 2).reshape(2 * I, n * H).t()) if False else None
    # 按专家逐个 GEMM（n=10，每个 27 us）
    one = torch.tensor(1.0, device=d)
    hs = []
    for j in range(n):
        hs.append(torch._scaled_mm(x8, w13e[j].t(), scale_a=one, scale_b=one,
                                   out_dtype=torch.bfloat16) * xs)   # [1, 2I] bf16
    hcat = torch.cat(hs, 0)                               # [n, 2I] bf16
    g = hcat[:, 0::2]; u = hcat[:, 1::2]
    act = torch.nn.functional.silu(g) * u                 # [n, I]
    as_ = act.float().abs().max().clamp_min(1e-6) / 448.0
    a8 = (act.float() / as_).to(torch.float8_e4m3fn)
    ys = torch.stack([torch._scaled_mm(a8[j:j+1], w2e[j].t(), scale_a=one, scale_b=one,
                                       out_dtype=torch.bfloat16)[0] * as_ for j in range(n)], 0)   # [n, H]
    w = torch.stack([tw[0][ti[0] == e].sum() for e in used])
    out = (ys.float() * w[:, None]).sum(0)
    return out.to(torch.bfloat16)


# 参考（bf16 精确解码）
def ref_moe(x, tw, ti):
    lutv = torch.tensor([0., .5, 1, 1.5, 2, 3, 4, 6, 0., -.5, -1, -1.5, -2, -3, -4, -6], device=d)
    def deq(p, s):
        e, n, kh = p.shape; k = kh * 2
        nib = torch.stack([(p & 0xF).long(), (p >> 4).long()], -1).reshape(e, n, k)
        return lutv[nib] * torch.exp2(s.float().reshape(e, n, k // 32) - 127.0).repeat_interleave(32, -1)
    out = torch.zeros(1, H, device=d, dtype=torch.float32)
    for j, e in enumerate(torch.unique(ti[0]).tolist()):
        m = ti[0] == e
        w = tw[0][m].sum()
        d13 = deq(w13[e:e+1], s13[e:e+1])[0]        # [2I, H]
        d2 = deq(w2[e:e+1], s2[e:e+1])[0]           # [H, I]
        h = x.float() @ d13.t()                      # [1, 2I]
        a = torch.nn.functional.silu(h[:, 0::2]) * h[:, 1::2]
        out += w * (a @ d2.t())
    return out.to(torch.bfloat16)

o1 = moe_fp8(x, tw, ti); torch.musa.synchronize()
o2 = ref_moe(x, tw, ti); torch.musa.synchronize()
rel = ((o1.float() - o2.float()).abs() / o2.float().abs().clamp_min(1e-3)).mean().item()
print(f"相对误差(均值)={rel:.4f}", flush=True)

n = 20
t0 = time.perf_counter()
for _ in range(n): moe_fp8(x, tw, ti)
torch.musa.synchronize()
ms = (time.perf_counter() - t0) / n * 1e3
print(f"fp8 decode MoE: {ms:.3f} ms/层 ⇒ 48 层 {ms*48:.1f} ms/步", flush=True)
