"""MUSA DMA 原语耗时标定：定位 tail 层 DMA 块 70 ms 到底花在哪。

对照四步（都用 pinned 135 MB 源）：
  A 纯 copy_（同 stream）
  B + torch.musa.stream() 上下文
  C + Event.record
  D + current_stream().wait_event
"""
import time, torch

dev = "musa:0"
MB = 135.0
n = int(MB * 2**20)
src = torch.empty(n, dtype=torch.uint8, pin_memory=True)
dst = torch.empty(n, dtype=torch.uint8, device=dev)
ev = torch.musa.Event()
s2 = torch.musa.Stream()


def timeit(fn, n_iter=5):
    fn()                     # warm
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / n_iter * 1000


def a():
    dst.copy_(src, non_blocking=True)


def b():
    with torch.musa.stream(s2):
        dst.copy_(src, non_blocking=True)


def c():
    with torch.musa.stream(s2):
        dst.copy_(src, non_blocking=True)
        ev.record(s2)


def d():
    with torch.musa.stream(s2):
        dst.copy_(src, non_blocking=True)
        ev.record(s2)
    torch.musa.current_stream().wait_event(ev)


def e():
    # 每轮新建 event（模拟每 chunk 建 event）
    with torch.musa.stream(s2):
        dst.copy_(src, non_blocking=True)
        torch.musa.Event().record(s2)


for name, fn in (("A copy", a), ("B stream", b), ("C +ev", c), ("D +wait", d), ("E new-ev", e)):
    ms = timeit(fn)
    print(f"{name:10s} {ms:8.2f} ms  ({MB / ms * 1000 / 1024:.2f} GB/s)", flush=True)
print("pinned src:", src.is_pinned(), "bytes:", n / 2**20, "MiB", flush=True)
