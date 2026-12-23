"""找 MUSA graph API 并用它做最小捕获。"""
import torch
import triton
import triton.language as tl

dev = "musa"
cands = [n for n in dir(torch.musa) if "raph" in n or "Stream" in n]
print("torch.musa graph-ish:", cands, flush=True)
print("torch.cuda.is_available:", torch.cuda.is_available(), flush=True)


@triton.jit
def _add1(X, N):
    pid = tl.program_id(0)
    offs = pid * 1024 + tl.arange(0, 1024)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    tl.store(X + offs, x + 1.0, mask=mask)


x = torch.zeros(4096, device=dev)
GraphCls = getattr(torch.musa, "MUSAGraph", None) or getattr(torch.cuda, "CUDAGraph", None)
print("GraphCls:", GraphCls, flush=True)
if GraphCls is None:
    raise SystemExit(0)
for _ in range(3):
    _add1[(4,)](x, 4096)
torch.musa.synchronize()
try:
    g = GraphCls()
    with torch.musa.graph(g) if hasattr(torch.musa, "graph") else torch.cuda.graph(g):
        for _ in range(3):
            _add1[(4,)](x, 4096)
    torch.musa.synchronize()
    g.replay()
    torch.musa.synchronize()
    print("CAPTURE OK; x[0]=", float(x[0]), flush=True)
except Exception as e:
    print("FAILED:", type(e).__name__, str(e).split("\n")[0][:140], flush=True)
