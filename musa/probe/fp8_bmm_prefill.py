"""prefill MoE 用 fp8 bmm 的可行性与精度：E=512 组、每组 160 行、K=2560、N=1280。"""
import time, torch
d = "musa:0"
torch.manual_seed(0)
E, m, K, N = 512, 160, 2560, 1280
# 真实量级：权重 ±0.19（MXFP4×2^-5），激活 ~N(0,1)
xb = (torch.randn(E, m, K, device=d) * 1.0).to(torch.bfloat16)
wb = (torch.randn(E, K, N, device=d) * 0.19).to(torch.bfloat16)
ref = torch.bmm(xb, wb)

xs = (xb.abs().max() / 448.0)
x8 = (xb / xs).to(torch.float8_e4m3fn)
ws = (wb.abs().max() / 448.0)
w8 = (wb / ws).to(torch.float8_e4m3fn)
def run_fp8():
    return torch.bmm(x8, w8)          # 输出 fp8
def bench(name, fn, post=None, n=5):
    o = fn(); torch.musa.synchronize()
    r = post(o) if post else o
    err = ((r.float() - ref.float()).abs().mean() / ref.float().abs().mean()).item()
    t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.musa.synchronize(); ms = (time.perf_counter()-t0)/n*1e3
    fl = 2*E*m*K*N
    print(f"{name}: {ms:6.2f} ms {fl/ms*1e-9:6.1f} TFLOPS  相对误差={err:.4f}", flush=True)
bench("bf16 bmm", lambda: torch.bmm(xb, wb))
bench("fp8  bmm(出 fp8→反量化)", run_fp8, post=lambda o: o.float() * xs * ws)
