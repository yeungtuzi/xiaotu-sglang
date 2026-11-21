import torch
d = "musa:0"; torch.manual_seed(0)
E, m, K, N = 64, 160, 2560, 1280
xb = torch.randn(E, m, K, device=d, dtype=torch.bfloat16)
wb = (torch.randn(E, K, N, device=d) * 0.19).to(torch.bfloat16)
ref = torch.bmm(xb, wb)
x8 = xb.to(torch.float8_e4m3fn); w8 = wb.to(torch.float8_e4m3fn)
o = torch.bmm(x8, w8)
print("ref 均值|.|:", float(ref.abs().mean()), flush=True)
print("fp8 输出 dtype:", o.dtype, " 均值|.|:", float(o.float().abs().mean()), flush=True)
print("fp8 输出非零比例:", float((o.float() != 0).float().mean()), flush=True)
print("fp8 输出最大值:", float(o.float().abs().max()), flush=True)
# 对照 mm（2D）
x2 = x8[0]; w2 = w8[0]
o2 = torch._scaled_mm(x2, w2, scale_a=torch.tensor(1.0, device=d), scale_b=torch.tensor(1.0, device=d), out_dtype=torch.bfloat16)
r2 = ref[0]
print("_scaled_mm 2D 均值|.|:", float(o2.abs().mean()), " 相对误差:", float(((o2.float()-r2.float()).abs().mean()/r2.float().abs().mean())))
