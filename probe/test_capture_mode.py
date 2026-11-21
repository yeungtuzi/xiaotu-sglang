"""测 capture_error_mode=relaxed/thread_local 下是否允许分配。"""
import sys

import torch

mode = sys.argv[1]
dev = "musa"
x = torch.randn(2560, device=dev, dtype=torch.bfloat16)
for _ in range(2):
    _ = x * 2.0
torch.musa.synchronize()
try:
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g, capture_error_mode=mode):
        _ = x * 2.0
    torch.musa.synchronize()
    g.replay()
    torch.musa.synchronize()
    print(f"RESULT {mode}: OK")
except Exception as e:
    print(f"RESULT {mode}: FAIL {str(e).splitlines()[0][:80]}")
