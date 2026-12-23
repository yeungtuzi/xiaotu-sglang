"""关键算子逐个测捕获（带 out= 优先），每 case 独立进程。"""
import sys, torchada, torch, triton, triton.language as tl
d = "musa:0"
case = sys.argv[1]
w = torch.randn(2560, 2560, device=d, dtype=torch.bfloat16)
x = torch.randn(4, 2560, device=d, dtype=torch.bfloat16)
o = torch.empty(4, 2560, device=d, dtype=torch.bfloat16)
o1 = torch.empty(4, device=d, dtype=torch.bfloat16)
idx = torch.tensor([1, 2], device=d)
osel = torch.empty(2, 2560, device=d, dtype=torch.bfloat16)

@triton.jit
def _rn(a_ptr, w_ptr, o_ptr, N: tl.constexpr, BN: tl.constexpr):
    off = tl.arange(0, BN); m = off < N
    v = tl.load(a_ptr + off, mask=m, other=0.0).to(tl.float32)
    ss = tl.sum(v * v, axis=0) / N
    r = tl.rsqrt(ss + 1e-5)
    wv = tl.load(w_ptr + off, mask=m, other=0.0).to(tl.float32)
    tl.store(o_ptr + off, (v * r * wv).to(tl.bfloat16), mask=m)

NB = 2560
cases = {
    "index_select_out": lambda: torch.index_select(w, 0, idx, out=osel),
    "silu_out": lambda: torch.nn.functional.silu(x, out=o),
    "rmsnorm_triton": lambda: _rn[(1,)](x, w[0], o[0], NB, 4096),
    "masked_fill_out": lambda: torch.masked_fill(x, x < 0, 0.0, out=o),
    "topk_alloc": lambda: torch.topk(x[0], 5),
    "argmax_alloc": lambda: torch.argmax(x[0], -1),
    "cumsum_out": lambda: torch.cumsum(x[0], 0, out=o1),
    "copy_out": lambda: o.copy_(x),
    "embed_index_select": lambda: torch.index_select(w, 0, torch.tensor([1, 2], device=d), out=osel),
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
    print(f"FAIL  {case}: {str(e).splitlines()[0][:70]}", flush=True)
