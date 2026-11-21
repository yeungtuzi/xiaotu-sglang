"""单 case 捕获测试 v2：区分"分配问题"与"MUDNN 不可捕获"。每 case 独立进程。"""
import sys, torchada, torch, triton, triton.language as tl
d = "musa:0"
case = sys.argv[1]
w = torch.randn(2560, 2560, device=d, dtype=torch.bfloat16)
x = torch.randn(1, 2560, device=d, dtype=torch.bfloat16)
o = torch.empty(1, 2560, device=d, dtype=torch.bfloat16)

ARENA = torch.empty(64 * 1024 * 1024, device=d, dtype=torch.uint8)   # 64MB 竞技场
_state = {"off": 0}

def arena_empty(*shape, **kw):
    n = 1
    for s in shape: n *= s
    nbytes = n * 2
    off = _state["off"]
    _state["off"] = (off + nbytes + 511) // 512 * 512
    return ARENA[off:off + nbytes].view(torch.bfloat16).view(*shape)

cases = {
    "mm_out": lambda: torch.mm(x, w, out=o),
    "mul_out": lambda: torch.mul(x, 2.0, out=o),
    "add_out": lambda: torch.add(x, x, out=o),
    "softmax_out": lambda: torch.softmax(x, -1, out=o),
    "bmm_out": lambda: torch.bmm(x.unsqueeze(0), w.unsqueeze(0), out=o.unsqueeze(0)),
    "shim_alloc": lambda: arena_empty(1, 2560),
}
if case == "shim_embed":
    fn = lambda: torch.nn.functional.embedding(torch.tensor([1, 2], device=d), w[:2])
elif case == "patched_embed":
    torch.empty = arena_empty
    fn = lambda: torch.nn.functional.embedding(torch.tensor([1, 2], device=d), w[:2])
else:
    fn = cases[case]
try:
    fn(); torch.musa.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    print(f"OK    {case}", flush=True)
except Exception as e:
    print(f"FAIL  {case}: {type(e).__name__} {str(e).splitlines()[0][:70]}", flush=True)
