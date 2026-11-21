"""验证 kernel 期望的 initial_state 布局是 [K,V] 还是 [V,K]。"""
import sys

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule_fwd  # noqa: E402

dev = "musa"
torch.manual_seed(1)
H, K, V = 2, 16, 16
scale = 1.0 / (K ** 0.5)
T = 64


def ref(q, k, v, g, beta, S0, T):
    S = S0.clone().float()[0]
    out = torch.zeros(1, T, H, V, device=dev, dtype=torch.float32)
    for t in range(T):
        gt, bt = g[0, t].float(), beta[0, t].float()
        kt, vt, qt = k[0, t].float(), v[0, t].float(), q[0, t].float()
        S = S * gt.exp()[:, None, None]
        for h in range(H):
            pred = S[h].T @ kt[h]
            S[h] = S[h] + bt[h] * torch.outer(kt[h], vt[h] - pred)
        for h in range(H):
            out[0, t, h] = scale * (S[h].T @ qt[h])
    return out


q = torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16) * 0.1
k = torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16) * 0.1
v = torch.randn(1, T, H, V, device=dev, dtype=torch.bfloat16) * 0.1
g = -torch.rand(1, T, H, device=dev, dtype=torch.float32) * 0.1
beta = torch.rand(1, T, H, device=dev, dtype=torch.float32)
cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
sti = torch.zeros(1, dtype=torch.int32, device=dev)
S0 = torch.randn(1, H, K, V, device=dev, dtype=torch.float32) * 0.5
r = ref(q, k, v, g, beta, S0, T)

for tag, st in (("[K,V] 直通", S0.clone()),
                ("[V,K] 转置", S0.transpose(-1, -2).contiguous())):
    o = chunk_gated_delta_rule_fwd(q, k, v, g, beta, scale, st, sti, cu, None)[1].float()
    torch.musa.synchronize()
    rel = float((o - r).abs().max() / r.abs().max())
    print(f"{tag}: shape={tuple(st.shape)} rel={rel:.3e} "
          f"{'OK ✅' if rel < 3e-2 else '错 ❌'}", flush=True)
