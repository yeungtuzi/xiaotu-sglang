"""MUSA graph 内存池：torch.musa.graph(g, pool=...) 下能否分配。"""
import torch

dev = "musa"
x = torch.randn(2560, device=dev, dtype=torch.bfloat16)

for label, kw in [
    ("no pool", {}),
    ("with pool handle", {"pool": torch.musa.graph_pool_handle()}),
]:
    for _ in range(2):
        y = torch.empty(64, device=dev)
        torch.musa.synchronize()
    try:
        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g, **kw):
            y = torch.empty(64, device=dev)
            z = x + 1.0
            w = torch.sigmoid(z)
        torch.musa.synchronize()
        g.replay()
        torch.musa.synchronize()
        print(f"  {label:20s} OK  (alloc+ops captured)", flush=True)
    except Exception as e:
        print(f"  {label:20s} FAIL {str(e).splitlines()[0][:90]}", flush=True)

# 再看看 memory 命名空间有什么可用
print("torch.musa.memory attrs:", [n for n in dir(torch.musa.memory) if "lloc" in n or "pool" in n.lower()][:12], flush=True)
