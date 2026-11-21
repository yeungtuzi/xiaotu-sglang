"""Inductor cudagraph（mode=reduce-overhead）在 MUSA 上能否工作？它内部会做静态内存规划。"""
import time, torch
d = "musa:0"

class Blk(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(2560, 2560, device=d, dtype=torch.bfloat16) * 0.02)
        self.n = torch.nn.Parameter(torch.ones(2560, device=d, dtype=torch.bfloat16))
    def forward(self, x):
        h = torch.nn.functional.rms_norm(x, (x.shape[-1],), self.n, 1e-5)
        return torch.nn.functional.silu(h @ self.w)

m = Blk().eval()
x = torch.randn(1, 2560, device=d, dtype=torch.bfloat16)

def bench(fn, tag, n=30):
    for _ in range(5): fn(x)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n): fn(x)
    torch.musa.synchronize()
    print(f"{tag}: {(time.perf_counter()-t0)/n*1e6:7.1f} us/call", flush=True)

bench(lambda t: m(t), "eager")
try:
    mc = torch.compile(m, mode="reduce-overhead", fullgraph=True)
    bench(lambda t: mc(t), "reduce-overhead(compiled)")
    print("indutor cudagraph: OK", flush=True)
except Exception as e:
    print(f"indutor cudagraph: FAIL {type(e).__name__} {str(e)[:150]}", flush=True)
try:
    md = torch.compile(m, mode="default", fullgraph=True)
    bench(lambda t: md(t), "default compiled")
except Exception as e:
    print(f"default compiled: FAIL {type(e).__name__} {str(e)[:120]}", flush=True)
