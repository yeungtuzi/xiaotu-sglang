"""图内 kernel 固定开销：N 个真实小 kernel 捕获成图后 replay 的每 kernel 成本。"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _small(X, Y, N: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    y = tl.load(X + i)
    tl.store(Y + i, y * 1.0001 + 0.5)


def build_graph(n_kern, hidden=2560):
    xs = [torch.randn(hidden, device="musa", dtype=torch.float32) for _ in range(n_kern)]
    ys = [torch.empty(hidden, device="musa", dtype=torch.float32) for _ in range(n_kern)]
    g = torch.musa.MUSAGraph()
    s = torch.musa.Stream()
    s.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(s):
        for _ in range(3):
            for k in range(n_kern):
                _small[(hidden // 256,)](xs[k], ys[k], hidden)
    torch.musa.current_stream().wait_stream(s)
    torch.musa.synchronize()
    with torch.musa.graph(g):
        for k in range(n_kern):
            _small[(hidden // 256,)](xs[k], ys[k], hidden)
    return g


for n in (100, 1000, 3000):
    g = build_graph(n)
    for _ in range(3):
        g.replay()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    R = 20
    for _ in range(R):
        g.replay()
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / R * 1e3
    print(f"  n={n:5d}: {ms:7.2f} ms  => {ms/n*1e3:5.2f} us/kernel", flush=True)
