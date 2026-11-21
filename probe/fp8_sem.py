import torch
d = "musa:0"
one = torch.tensor(1.0, device=d)
for (M, K, N) in [(128, 256, 1), (128, 256, 64), (4096, 4096, 4096)]:
    A8 = torch.randn(M, K, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    B8 = torch.randn(K, N, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    ref = A8.to(torch.bfloat16) @ B8.to(torch.bfloat16)
    got = torch._scaled_mm(A8, B8, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
    rel = ((got.float() - ref.float()).abs().mean() / ref.float().abs().mean()).item()
    print(f"M={M} K={K} N={N}: out.dtype={got.dtype} 平均|got|={got.float().abs().mean():.4f} 平均|ref|={ref.float().abs().mean():.4f} 相对误差={rel:.4f}", flush=True)
