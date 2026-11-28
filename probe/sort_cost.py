"""量一下 MUSA 上 argsort/bincount/unique 的真实代价（它们在 MoE 热路径每层各一次）。

J352 采样显示主线程 52% 停在 `_order = torch.argsort(_fids, stable=True)`，
本探针用来区分「argsort 真的慢」还是「host 只是在那里等设备」。
"""
import time
import torch

dev = "musa:0"
N, E = 49152, 384
g = torch.Generator().manual_seed(0)
x = torch.randint(0, E, (N,), generator=g).to(torch.long).to(dev)


def bench(name, fn, iters=50, warmup=5):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    t_host = (time.perf_counter() - t0) / iters * 1e3
    torch.musa.synchronize()
    t_all = (time.perf_counter() - t0) / iters * 1e3
    print(f"{name:38s} host={t_host:7.3f} ms/次   含同步={t_all:7.3f} ms", flush=True)


bench("argsort(stable=True)", lambda: torch.argsort(x, stable=True))
bench("argsort()", lambda: torch.argsort(x))
bench("sort()", lambda: torch.sort(x))
bench("bincount(minlength=E+1)", lambda: torch.bincount(x, minlength=E + 1))
bench("unique()", lambda: torch.unique(x))
bench("cumsum", lambda: torch.cumsum(torch.bincount(x, minlength=E + 1), 0))
y = torch.randint(0, E, (N,), generator=g).to(torch.long).to(dev)
bench("tolist() 384", lambda: torch.bincount(x, minlength=E + 1)[:E].tolist())
