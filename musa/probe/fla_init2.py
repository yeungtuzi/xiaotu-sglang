"""确认：非零 initial_state 是被完全忽略，还是部分应用。"""
import sys

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule_fwd  # noqa: E402

dev = "musa"
torch.manual_seed(1)
H, K, V = 2, 16, 16
scale = 1.0 / (K ** 0.5)
for T in (64, 128):
    q = torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16) * 0.1
    k = torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16) * 0.1
    v = torch.randn(1, T, H, V, device=dev, dtype=torch.bfloat16) * 0.1
    g = -torch.rand(1, T, H, device=dev, dtype=torch.float32) * 0.1
    beta = torch.rand(1, T, H, device=dev, dtype=torch.float32)
    cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
    sti = torch.zeros(1, dtype=torch.int32, device=dev)
    S0 = torch.zeros(1, H, K, V, device=dev, dtype=torch.float32)
    SN = torch.randn(1, H, K, V, device=dev, dtype=torch.float32) * 0.5
    o0 = chunk_gated_delta_rule_fwd(q, k, v, g, beta, scale, S0, sti, cu, None)[1].float()
    oN = chunk_gated_delta_rule_fwd(q, k, v, g, beta, scale, SN.clone(), sti, cu, None)[1].float()
    torch.musa.synchronize()
    rel = float((oN - o0).abs().max() / o0.abs().max())
    print(f"T={T}: |out(S≠0) - out(S=0)| 相对={rel:.3e}  "
          f"{'被完全忽略' if rel < 1e-3 else '有被使用（但仍错）'}", flush=True)
