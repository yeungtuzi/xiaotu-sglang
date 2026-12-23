"""fp8 bmm 能否输出 bf16（out= / out_dtype），避免 fp8 输出饱和与精度损失。"""
import torch
d = "musa:0"; torch.manual_seed(0)
E, m, K, N = 64, 160, 2560, 1280
xb = torch.randn(E, m, K, device=d, dtype=torch.bfloat16)
wb = (torch.randn(E, K, N, device=d) * 0.19).to(torch.bfloat16)
x8 = (xb / (xb.abs().max() / 448.0)).to(torch.float8_e4m3fn)
sx = (xb.abs().max() / 448.0); sw = (wb.abs().max() / 448.0)
w8 = (wb / sw).to(torch.float8_e4m3fn)
ref = torch.bmm(xb, wb)
out16 = torch.empty(E, m, N, device=d, dtype=torch.bfloat16)
for name, fn in [
    ("bmm(out=bf16)", lambda: torch.bmm(x8, w8, out=out16)),
    ("baddbmm(out=bf16)", lambda: torch.baddbmm(torch.zeros_like(out16), x8, w8, out=out16)),
]:
    try:
        r = fn(); torch.musa.synchronize()
        err = ((r.float()*(sx*sw) - ref.float()).abs().mean() / ref.float().abs().mean()).item()
        print(f"{name}: OK dtype={r.dtype} 相对误差={err:.4f}", flush=True)
    except Exception as e:
        print(f"{name}: FAIL {type(e).__name__} {str(e)[:80]}", flush=True)
