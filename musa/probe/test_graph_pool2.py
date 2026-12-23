"""单 case/进程：带 pool handle 捕获分配。用法: script.py pool|nopool"""
import sys

import torch

dev = "musa"
use_pool = len(sys.argv) > 1 and sys.argv[1] == "pool"
x = torch.randn(2560, device=dev, dtype=torch.bfloat16)
for _ in range(2):
    _ = torch.empty(64, device=dev)
    _ = x + 1.0
torch.musa.synchronize()
kw = {"pool": torch.musa.graph_pool_handle()} if use_pool else {}
try:
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g, **kw):
        y = torch.empty(64, device=dev)
        z = torch.sigmoid(x + 1.0)
    torch.musa.synchronize()
    g.replay()
    torch.musa.synchronize()
    print(f"RESULT {'pool' if use_pool else 'nopool'}: OK")
except Exception as e:
    print(f"RESULT {'pool' if use_pool else 'nopool'}: FAIL {str(e).splitlines()[0][:80]}")
