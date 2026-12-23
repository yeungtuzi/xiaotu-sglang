"""prefill MoE 的 fp8 grouped GEMM：有哪些 API、各多快（8192 token × 10 专家 = 81920 slots, K=2560, N=1280）。"""
import time, torch
d = "musa:0"
one = torch.tensor(1.0, device=d)
print("有 _scaled_grouped_mm:", hasattr(torch, "_scaled_grouped_mm"), flush=True)
print("有 _grouped_mm:", hasattr(torch, "_grouped_mm"), flush=True)
S, K, N, E = 81920, 2560, 1280, 512
m = S // E          # 每专家 160 行
x8 = torch.randn(S, K, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
w8 = torch.randn(E, N, K, device=d, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
offs = torch.arange(1, E + 1, device=d, dtype=torch.int32) * m

def bench(name, fn, n=3):
    try:
        fn(); torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(n): fn()
        torch.musa.synchronize()
        s = (time.perf_counter() - t0) / n
        fl = 2 * S * K * N
        print(f"{name}: {s*1e3:7.2f} ms  {fl/s/1e12:6.1f} TFLOPS", flush=True)
    except Exception as e:
        print(f"{name}: FAIL {type(e).__name__} {str(e)[:90]}", flush=True)

if hasattr(torch, "_scaled_grouped_mm"):
    sa = torch.ones(E, device=d, dtype=torch.float32)
    sb = torch.ones(E, device=d, dtype=torch.float32)
    bench("_scaled_grouped_mm fp8", lambda: torch._scaled_grouped_mm(x8, w8.transpose(1, 2), sa, sb, offs, out_dtype=torch.bfloat16))
# 对照：bf16 padded bmm（当前 prefill 用的形态）
xb = torch.randn(E, m, K, device=d, dtype=torch.bfloat16)
wb = torch.randn(E, K, N, device=d, dtype=torch.bfloat16)
bench("bf16 bmm padded", lambda: torch.bmm(xb, wb))
# 对照：fp8 bmm 是否可跑（输出类型？）
try:
    r = torch.bmm(x8[:E].reshape(E, 1, K).expand(E, m, K).contiguous()[:1], w8[:1].transpose(1, 2))
    print("fp8 bmm 输出 dtype:", r.dtype, flush=True)
except Exception as e:
    print("fp8 bmm FAIL", str(e)[:80], flush=True)
