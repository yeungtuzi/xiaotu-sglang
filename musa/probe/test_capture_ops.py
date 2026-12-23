"""逐算子测试 MUSA graph capture 合法性。"""
import torch

dev = "musa"
results = {}


def try_op(name, fn):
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
        results[name] = "OK"
    except Exception as e:
        results[name] = "FAIL " + str(e).split("\n")[0][:70].replace("\n", " ")


x = torch.randn(2560, device=dev, dtype=torch.bfloat16)
i = torch.zeros(8, device=dev, dtype=torch.long)
big = torch.randn(512, 512, device=dev, dtype=torch.bfloat16)

try_op("torch.empty", lambda: torch.empty(4, device=dev, dtype=torch.long))
try_op("torch.arange", lambda: torch.arange(8, device=dev, dtype=torch.long))
try_op("torch.ones(int64)", lambda: torch.ones(8, device=dev, dtype=torch.long))
try_op("torch.zeros_like", lambda: torch.zeros_like(i))
try_op("torch.full", lambda: torch.full((4,), 3, device=dev, dtype=torch.long))
try_op("torch.where", lambda: torch.where(i.ne(0), i, torch.zeros_like(i)))
try_op("torch.cat", lambda: torch.cat([x, x]))
try_op("torch.index_select", lambda: torch.index_select(x, 0, torch.zeros(4, device=dev, dtype=torch.long)))
try_op("mm", lambda: torch.mm(big, big))
try_op("sum", lambda: x.sum())
try_op("torch.tensor(cpu)", lambda: torch.tensor([1, 2, 3], device=dev))
try_op("nonzero-free searchsorted", lambda: torch.searchsorted(torch.arange(8, device=dev), torch.arange(4, device=dev)))

for k, v in results.items():
    print(f"  {k:28s} {v}", flush=True)
