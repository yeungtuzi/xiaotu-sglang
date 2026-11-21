"""单 case/进程：判定捕获期什么被禁止。用法: script.py empty|mul|mm|triton"""
import sys

import torch
import triton
import triton.language as tl

case = sys.argv[1]
dev = "musa"


@triton.jit
def _k(X, N):
    pid = tl.program_id(0)
    offs = pid * 1024 + tl.arange(0, 1024)
    m = offs < N
    v = tl.load(X + offs, mask=m, other=0.0)
    tl.store(X + offs, v + 1.0, mask=m)


x = torch.randn(2560, device=dev, dtype=torch.bfloat16)
a = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
b = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
out = torch.empty(2560, device=dev, dtype=torch.bfloat16)

fns = {
    "empty": lambda: torch.empty(8, device=dev),
    "mul": lambda: x * 2.0,
    "mm": lambda: torch.mm(a, b),
    "triton": lambda: _k[(3,)](out, 2560),
}
fn = fns[case]
for _ in range(2):
    fn()
torch.musa.synchronize()
try:
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        fn()
    torch.musa.synchronize()
    g.replay()
    torch.musa.synchronize()
    print(f"RESULT {case}: OK")
except Exception as e:
    print(f"RESULT {case}: FAIL {str(e).splitlines()[0][:70]}")
