"""验证假设：`torch.argsort`/`bincount`/`unique` 在 MUSA 上会做 device→host 同步。

J352/J353 采样显示主线程 52–57% 停在 `_order = torch.argsort(...)` 这一句，
但空队列下单独测只有 0.18 ms 且几乎异步（`probe/sort_cost.py`）。
本探针在调用前**先塞满 ~200 ms 的设备工作**，再测该算子的 host 端耗时：
  host 耗时骤增 ⇒ 该算子内部有同步（在服务里就会把整条流水线排空）；
  host 耗时不变 ⇒ 它是异步的，采样停在那一行另有原因。
"""
import time
import torch

dev = "musa:0"
N, E = 49152, 384
g = torch.Generator().manual_seed(0)
x = torch.randint(0, E, (N,), generator=g).to(torch.long).to(dev)
buf = torch.empty(64 * 1024 * 1024 // 2, dtype=torch.bfloat16, device=dev)   # 128 MB
src = torch.zeros_like(buf)


def fill_queue(ms=200):
    """塞 ~ms 毫秒的设备工作（大张量拷贝）。"""
    for _ in range(4):
        buf.copy_(src)


def bench(name, fn, iters=20):
    # 空队列
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    h_empty = (time.perf_counter() - t0) / iters * 1e3
    torch.musa.synchronize()
    # 满队列：每次调用前塞 4 个大拷贝
    fill_queue()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fill_queue()
        fn()
    h_full = (time.perf_counter() - t0) / iters * 1e3
    torch.musa.synchronize()
    t_fill = 0.0
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fill_queue()
    t_fill = (time.perf_counter() - t0) / iters * 1e3
    torch.musa.synchronize()
    print(f"{name:34s} 空队列 host={h_empty:7.3f} ms | 满队列 host={h_full - t_fill:7.3f} ms "
          f"(塞队列本身 {t_fill:.1f} ms)", flush=True)


bench("argsort(stable=True)", lambda: torch.argsort(x, stable=True))
bench("argsort()", lambda: torch.argsort(x))
bench("bincount(minlength=E+1)", lambda: torch.bincount(x, minlength=E + 1))
bench("cumsum(385)", lambda: torch.cumsum(torch.bincount(x, minlength=E + 1), 0))
bench("tolist()", lambda: torch.bincount(x, minlength=E + 1)[:E].tolist())
bench("unique()", lambda: torch.unique(x))
bench("where+full_like", lambda: torch.where(x < E, x, torch.full_like(x, E)))
