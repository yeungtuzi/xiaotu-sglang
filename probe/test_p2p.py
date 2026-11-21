"""测 MUSA 的 P2P 能力与延迟（GPU1 <-> GPU2）。"""
import time

import torch

n = torch.musa.device_count()
print("device_count =", n, flush=True)
props = []
for i in range(n):
    p = torch.musa.get_device_properties(i)
    props.append(p)
    print(f"  dev{i}: {p.name} p2p_domains={getattr(p, 'pci_domain_id', '?')}", flush=True)

a, b = 1, 2
print("can_access_peer(1,2) =", torch.musa.can_device_access_peer(a, b) if hasattr(torch.musa, "can_device_access_peer") else "N/A", flush=True)

x = torch.randn(2560, device=f"musa:{a}", dtype=torch.float16)
y = torch.empty_like(x).to(f"musa:{b}")
torch.musa.synchronize()
try:
    y.copy_(x)                                  # 隐式 P2P
    torch.musa.synchronize()
    print("implicit p2p copy OK, max_err =", float((y.cpu() - x.cpu()).abs().max()), flush=True)
except Exception as ex:
    print("implicit p2p FAIL:", str(ex)[:100], flush=True)

# 延迟：小消息 device->device
for size in (2560, 10240):
    src = torch.randn(size, device=f"musa:{a}", dtype=torch.float16)
    dst = torch.empty(size, device=f"musa:{b}", dtype=torch.float16)
    for _ in range(20):
        dst.copy_(src)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    R = 200
    for _ in range(R):
        dst.copy_(src)
    torch.musa.synchronize()
    us = (time.perf_counter() - t0) / R * 1e6
    print(f"copy {size*2}B dev{a}->dev{b}: {us:6.2f} us  ({size*2/us/1e3:.0f} GB/s)", flush=True)
