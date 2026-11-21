"""隔离：1) _scaled_mm 与 bf16 mm 数值/耗时对比；2) decode 各步耗时分解。"""
import time, torch, importlib.util
d = "musa:0"
spec = importlib.util.spec_from_file_location("fe", "/home/mccuseradmin/s5000/probe/fp8_expand.py")
fe = importlib.util.module_from_spec(spec); spec.loader.exec_module(fe)
one = torch.tensor(1.0, device=d)
H, N = 2560, 12800
W8 = torch.randn(N, H, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
W16 = W8.to(torch.bfloat16)
x = torch.randn(1, H, device=d, dtype=torch.bfloat16)
xs = (x.abs().max() / 448.0).clamp_min(1e-6)
x8c = (x / xs).to(torch.float8_e4m3fn).t().contiguous()
def t(name, fn, n=20):
    fn(); torch.musa.synchronize(); t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.musa.synchronize(); print(f"  {name}: {(time.perf_counter()-t0)/n*1e6:8.1f} us", flush=True)
r_sm = torch._scaled_mm(W8, x8c, scale_a=one, scale_b=one, out_dtype=torch.bfloat16).float() * xs
r_mm = (W16 @ x.t()).float()
print("scaled_mm vs bf16 mm 相对误差:", float(((r_sm - r_mm).abs() / r_mm.abs().clamp_min(1e-3)).mean()), flush=True)
t("_scaled_mm[12800x2560, 2560x1]", lambda: torch._scaled_mm(W8, x8c, scale_a=one, scale_b=one, out_dtype=torch.bfloat16))
t("bf16 mm  [12800x2560, 2560x1]", lambda: torch.mm(W16, x.t()))
# 分解：expand / gather / bmm
E, I = 512, 640
w13 = torch.randint(0, 256, (E, 2*I, H//2), dtype=torch.uint8, device=d)
s13 = torch.randint(119, 123, (E, 2*I, H//32), dtype=torch.uint8, device=d)
w2 = torch.randint(0, 256, (E, H, I//2), dtype=torch.uint8, device=d)
s2 = torch.randint(119, 123, (E, H, I//32), dtype=torch.uint8, device=d)
lut = fe.build_lut(d)
used = torch.arange(10, device=d)
t("gather w13[10]", lambda: w13[used])
t("expand w13 -> fp8 [12800,2560]", lambda: fe.expand(w13[used], s13[used], lut))
W2e = fe.expand(w2[used], s2[used], lut).to(torch.bfloat16)
a16 = torch.randn(10, I, 1, device=d, dtype=torch.bfloat16)
t("bmm [10,2560,640]x[10,640,1]", lambda: torch.bmm(W2e, a16))
