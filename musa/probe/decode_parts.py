"""decode MoE 各分项在真实形状下的耗时（找出 2.4 ms/层到底花在哪）。"""
import time, torch, importlib.util
d = "musa:0"
def load(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
fe = load("/home/mccuseradmin/s5000/probe/fp8_expand.py", "fe")
lut = fe.build_lut(d)
torch.manual_seed(0)
E, H, I, TOPK = 512, 2560, 640, 10
w13 = torch.randint(0, 256, (E, 2*I, H//2), dtype=torch.uint8, device=d)
s13 = torch.randint(119, 123, (E, 2*I, H//32), dtype=torch.uint8, device=d)
w2 = torch.randint(0, 256, (E, H, I//2), dtype=torch.uint8, device=d)
s2 = torch.randint(119, 123, (E, H, I//32), dtype=torch.uint8, device=d)
eidx = torch.randint(0, E, (TOPK,), dtype=torch.long, device=d)
x = torch.randn(1, H, device=d, dtype=torch.bfloat16)
one = torch.tensor(1.0, device=d)

def t(name, fn, n=10):
    fn(); torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.musa.synchronize()
    print(f"{name}: {(time.perf_counter()-t0)/n*1e6:8.1f} us", flush=True)

t("gather w13[10] (24.6 MB)", lambda: w13[eidx])
t("gather w2[10]  (12.3 MB)", lambda: w2[eidx])
g13 = w13[eidx]; g2 = w2[eidx]
t("expand w13 -> fp8 (32.8 MB)", lambda: fe.expand(g13, s13[eidx], lut))
t("expand w2  -> fp8 (16.4 MB)", lambda: fe.expand(g2, s2[eidx], lut))
w13e = fe.expand(g13, s13[eidx], lut).reshape(2*I*TOPK, H)
w2e = fe.expand(g2, s2[eidx], lut)
x8 = (x / (x.abs().max()/448.0)).to(torch.float8_e4m3fn)
t("mm fp8 [1,2560]x[2560,12800] (gate_up)", lambda: torch.mm(x8, w13e.t()))
out = torch.empty((TOPK, 1, H), dtype=torch.bfloat16, device=d)
a8 = torch.randn(TOPK, 1, I, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
w2f = w2e.to(torch.bfloat16)
t("bmm down bf16 [10,1,640]x[10,640,2560]", lambda: torch.bmm(a8.to(torch.bfloat16), w2f.transpose(1, 2), out=out))
o2 = torch.zeros(1, H, dtype=torch.bfloat16, device=d)
t("index_add_ 散射", lambda: o2.index_add_(0, torch.zeros(TOPK, dtype=torch.long, device=d), torch.randn(TOPK, H, device=d, dtype=torch.bfloat16)))
