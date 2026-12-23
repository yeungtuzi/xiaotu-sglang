"""prefill MoE 全 fp8 通路：LUT 展开 → fp8 bmm(out=bf16) → swiglu → fp8 bmm → 散射。
   对照 bf16 精确路径，验证正确性 + 测时（T=8192, topk=10, E=512）。"""
import time, torch, importlib.util
d = "musa:0"
def load(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
fe = load("/home/mccuseradmin/s5000/probe/fp8_expand.py", "fe")
lut = fe.build_lut(d)
torch.manual_seed(0)
E, H, I, TOPK, T = 512, 2560, 640, 10, 8192
w13 = torch.randint(0, 256, (E, 2*I, H//2), dtype=torch.uint8, device=d)
s13 = torch.randint(119, 123, (E, 2*I, H//32), dtype=torch.uint8, device=d)
w2 = torch.randint(0, 256, (E, H, I//2), dtype=torch.uint8, device=d)
s2 = torch.randint(119, 123, (E, H, I//32), dtype=torch.uint8, device=d)
x = torch.randn(T, H, device=d, dtype=torch.bfloat16)
tw = torch.rand((T, TOPK), device=d)
ti = torch.randint(0, E, (T, TOPK), dtype=torch.int32, device=d)

def route(ti):
    flat = ti.reshape(-1).long()
    order = torch.argsort(flat, stable=True)
    ids = flat[order]
    cnt = torch.bincount(ids, minlength=E)
    m_pad = int(cnt.max().item())
    m_pad = (m_pad + 7) // 8 * 8
    starts = torch.cumsum(cnt, 0) - cnt
    pos = torch.arange(ids.numel(), device=d) - starts[ids]
    tok = order // TOPK
    return ids, order, cnt, starts, pos, tok, m_pad

def build_pad_x(x, tok, ids, pos, m_pad):
    Xp = torch.zeros((E, m_pad, H), device=d, dtype=torch.bfloat16)
    Xp[ids, pos] = x[tok]
    sx = (Xp.abs().max() / 448.0).clamp_min(1e-6)
    X8 = (Xp / sx).to(torch.float8_e4m3fn)
    return X8, sx

def fp8_path():
    ids, order, cnt, starts, pos, tok, m_pad = route(ti)
    X8, sx = build_pad_x(x, tok, ids, pos, m_pad)
    w13e = fe.expand(w13, s13, lut)                     # [E, 2I, H] fp8（整层展开）
    sw13 = (2.0 ** (119 - 127))                          # 权重已按真实尺度展开，fp8 内已是真实值
    gu = torch.empty((E, m_pad, 2*I), device=d, dtype=torch.bfloat16)
    torch.bmm(X8, w13e.transpose(1, 2), out=gu)          # fp8×fp8 → bf16
    gu = gu * sx
    act = torch.nn.functional.silu(gu[..., 0::2]) * gu[..., 1::2]     # [E,m_pad,I] bf16
    sa = (act.abs().max() / 448.0).clamp_min(1e-6)
    a8 = (act / sa).to(torch.float8_e4m3fn)
    w2e = fe.expand(w2, s2, lut)                         # [E, H, I] fp8
    dn = torch.empty((E, m_pad, H), device=d, dtype=torch.bfloat16)
    torch.bmm(a8, w2e.transpose(1, 2), out=dn)
    dn = dn * sa
    wv = torch.zeros(T, device=d); wv.index_add_(0, tok, tw.reshape(-1)[order])
    out = torch.zeros(T, H, device=d, dtype=torch.bfloat16)
    out.index_add_(0, tok, dn[ids, pos] * wv[tok, None].to(torch.bfloat16))
    return out

def bf16_ref():
    ids, order, cnt, starts, pos, tok, m_pad = route(ti)
    lutv = torch.tensor([0., .5, 1, 1.5, 2, 3, 4, 6, 0., -.5, -1, -1.5, -2, -3, -4, -6], device=d)
    def deq(p, s):
        e, n, kh = p.shape; k = kh*2
        nib = torch.stack([(p & 0xF).long(), (p >> 4).long()], -1).reshape(e, n, k)
        return (lutv[nib] * torch.exp2(s.float().reshape(e, n, k//32) - 127.0).repeat_interleave(32, -1))
    Xp = torch.zeros((E, m_pad, H), device=d, dtype=torch.bfloat16); Xp[ids, pos] = x[tok]
    gu = torch.bmm(Xp, deq(w13, s13).to(torch.bfloat16).transpose(1, 2))
    act = (torch.nn.functional.silu(gu[..., 0::2]) * gu[..., 1::2]).to(torch.bfloat16)
    dn = torch.bmm(act, deq(w2, s2).to(torch.bfloat16).transpose(1, 2))
    wv = torch.zeros(T, device=d); wv.index_add_(0, tok, tw.reshape(-1)[order])
    out = torch.zeros(T, H, device=d, dtype=torch.bfloat16)
    out.index_add_(0, tok, dn[ids, pos] * wv[tok, None].to(torch.bfloat16))
    return out

# ---- 正确性：小规模（参考路径需物化 bf16 权重）----
E0, T0 = 64, 1024
w13s, s13s, w2s, s2s = w13[:E0], s13[:E0], w2[:E0], s2[:E0]
xs_, tws, tis = x[:T0], tw[:T0], torch.randint(0, E0, (T0, TOPK), dtype=torch.int32, device=d)
_g = dict(E=E0, w13=w13s, s13=s13s, w2=w2s, s2=s2s, x=xs_, tw=tws, ti=tis)
import types
def run_with(env):
    import sys
    m = sys.modules[__name__]
    old = {k: getattr(m, k) for k in env}
    for k, v in env.items(): setattr(m, k, v)
    try:
        return m.fp8_path(), m.bf16_ref()
    finally:
        for k, v in old.items(): setattr(m, k, v)
o8, ob = run_with(_g)
err = ((o8.float() - ob.float()).abs().mean() / ob.float().abs().mean()).item()
print(f"[E=64,T=1024] fp8 vs bf16 相对误差={err:.4f}", flush=True)
for _ in range(2): fp8_path()
torch.musa.synchronize(); t0 = time.perf_counter()
fp8_path(); torch.musa.synchronize(); print(f"fp8 全通路: {(time.perf_counter()-t0)*1e3:.1f} ms", flush=True)
