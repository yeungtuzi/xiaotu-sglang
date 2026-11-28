"""ds41f 单位:encoder 层 MoE 的 fp8 GEMM 设备下限（T=8192，全 384 专家等价）。
只测 GEMM 本身，不含 fp4→fp8 展开、散播、DMA。"""
import time, torch
d = "musa:0"
T, H, I, E = 8192, 5120, 2304, 384
x = torch.randn(T, H, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
w13 = torch.randn(H, 2 * I, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
w2 = torch.randn(I, H, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
# 全 384 专家的等效计算量：每个 token 只算 6 个专家 ⇒ 用 6/E 缩放后的形状更贴实际
topk = 6
M = T * topk // E  # 等效每专家平均 token 数 = 128
xg = torch.randn(M, H, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
h = torch.empty(M, 2 * I, device=d, dtype=torch.bfloat16)
a = torch.empty(M, I, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
y = torch.empty(M, H, device=d, dtype=torch.bfloat16)

def t(fn, n=5):
    fn(); torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / n * 1000

gu = t(lambda: torch.bmm(xg.unsqueeze(0), w13.unsqueeze(0), out=h.unsqueeze(0)))
dn = t(lambda: torch.bmm(a.unsqueeze(0), w2.unsqueeze(0), out=y.unsqueeze(0)))
fl = 2 * (8192 * topk) * (2 * H * I + I * H) / 1e9
print(f"per-expert-avg M={M}: gate_up={gu:.2f} ms  down={dn:.2f} ms  "
      f"=> layer DEV floor ≈ {gu + dn:.2f} ms (one big bmm of the same FLOPs)", flush=True)
# 一次大 GEMM 的对照（384 专家合计等价 FLOPs）
X = torch.randn(8192 * 6, H, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
big1 = t(lambda: torch.mm(X, w13))
big2 = t(lambda: torch.empty(8192 * 6, I, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn) @ w2)
print(f"one-shot equivalent: X@w13={big1:.2f} ms  act@w2={big2:.2f} ms (FLOPs={fl:.1f} GFLOP)", flush=True)
