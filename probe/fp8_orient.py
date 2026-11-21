"""测 fp8 GEMM 三种朝向的速度（decode 与 prefill 形状），决定 MoE 用哪种。"""
import time, torch
d = "musa:0"
def t(name, fn, n=20):
    try:
        fn(); torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(n): fn()
        torch.musa.synchronize()
        us = (time.perf_counter() - t0) / n * 1e6
        print(f"{name}: {us:8.1f} us", flush=True)
    except Exception as e:
        print(f"{name}: FAIL {type(e).__name__} {str(e)[:100]}", flush=True)

H, I10 = 2560, 12800           # decode: 10 专家 × 1280 行
W = torch.randn(I10, H, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)   # [N,K] 行主序
x1 = torch.randn(1, H, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
x1c = x1.t().contiguous()      # [K,1]
s1 = torch.tensor(1.0, device=d)
t("decode GEMV: scaled_mm(W[N,K], x[K,1])", lambda: torch._scaled_mm(W, x1c, scale_a=s1, scale_b=s1, out_dtype=torch.bfloat16))
t("decode GEMV: mm(W, x[K,1])", lambda: torch.mm(W, x1c))
t("decode GEMV: mm(x[1,K], W.T)", lambda: torch.mm(x1, W.t()))
Wc = W.t().contiguous()        # [K,N]
t("decode GEMV: mm(x[1,K], Wc[K,N])", lambda: torch.mm(x1, Wc))
# prefill: T=8192
Tp = 8192
xp = torch.randn(Tp, H, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
t("prefill: mm(x[8192,K], W.T)", lambda: torch.mm(xp, W.t()), 5)
t("prefill: mm(x[8192,K], Wc[K,N])", lambda: torch.mm(xp, Wc), 5)
