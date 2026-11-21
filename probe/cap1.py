"""单 case 捕获测试（每 case 独立进程，避免错误污染）。用法: cap1.py <case>"""
import sys, torchada, torch, triton, triton.language as tl
d = "musa:0"
case = sys.argv[1]
w = torch.randn(2560, 2560, device=d, dtype=torch.bfloat16)
x = torch.randn(1, 2560, device=d, dtype=torch.bfloat16)
o_t = torch.empty(4096, device=d, dtype=torch.bfloat16)

@triton.jit
def _k(a_ptr, o_ptr, BN: tl.constexpr):
    off = tl.arange(0, BN)
    tl.store(o_ptr + off, tl.load(a_ptr + off) * 2.0)

cases = {
    "alloc": lambda: torch.empty(4, device=d),
    "alloc_big": lambda: torch.empty(1024 * 1024, device=d),
    "mm": lambda: torch.mm(x, w),
    "mul": lambda: x * 2.0,
    "triton_out": lambda: _k[(1,)](x, o_t, 4096),
    "triton_alloc": lambda: _k[(1,)](x, torch.empty(4096, device=d, dtype=torch.bfloat16), 4096),
}
fn = cases[case]
try:
    fn(); torch.musa.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    print(f"OK    {case}", flush=True)
except Exception as e:
    print(f"FAIL  {case}: {type(e).__name__} {str(e).splitlines()[0][:80]}", flush=True)
