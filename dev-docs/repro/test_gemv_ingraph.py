#!/usr/bin/env python3
"""图内测 shared-expert 形状的 GEMV：bf16 线性 vs fp8(torch._scaled_mm 若可用)。"""
import torch

torch.musa.set_device(0)
dev = "musa"
REP = 50


def time_graph(fn, rep=REP, reps=10):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        for _ in range(rep):
            fn()
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(reps):
        g.replay()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / (reps * rep) * 1000


H = 2560
for N, K, name in ((1280, 2560, "gate_up"), (2560, 640, "down")):
    x = torch.randn(1, K, dtype=torch.bfloat16, device=dev)
    W = torch.randn(N, K, dtype=torch.bfloat16, device=dev)
    lin = torch.nn.Linear(K, N, bias=False, dtype=torch.bfloat16, device=dev)
    with torch.no_grad():
        lin.weight.copy_(W)
    t = time_graph(lambda: lin(x))
    gb = N * K * 2 / 1e9
    print(f"bf16 {name} [{N}x{K}]: {t:7.1f} µs -> {gb / (t*1e-6):6.1f} GB/s "
          f"(DRAM 下限 {gb/1.3e3*1e3:5.1f} µs)")

# gate_up + act + down 三段串起来（shared expert 的真实形状）
x = torch.randn(1, H, dtype=torch.bfloat16, device=dev)
gu = torch.nn.Linear(H, 1280, bias=False, dtype=torch.bfloat16, device=dev)
dn = torch.nn.Linear(640, H, bias=False, dtype=torch.bfloat16, device=dev)


def shared_mlp():
    g = gu(x)
    a, b = g[:, :640], g[:, 640:]
    h = torch.nn.functional.silu(a) * b
    return dn(h)


t = time_graph(shared_mlp)
print(f"shared-expert 三段合计: {t:7.1f} µs  (48 层 -> {t*48/1000:.2f} ms/步)")
