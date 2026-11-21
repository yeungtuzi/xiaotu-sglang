"""FLA chunked kernel 在真实失败长度下的正确性（零初值，[V,K] 布局）。"""
import sys

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule_fwd  # noqa: E402

dev = "musa"
torch.manual_seed(3)
H, K, V = 2, 16, 16
scale = 1.0 / (K ** 0.5)


def ref(q, k, v, g, beta, T):
    S = torch.zeros(H, K, V, device=dev, dtype=torch.float32)
    out = torch.zeros(1, T, H, V, device=dev, dtype=torch.float32)
    for t in range(T):
        gt, bt = g[0, t].float(), beta[0, t].float()
        kt, vt, qt = k[0, t].float(), v[0, t].float(), q[0, t].float()
        S = S * gt.exp()[:, None, None]
        for h in range(H):
            S[h] = S[h] + bt[h] * torch.outer(kt[h], vt[h] - S[h].T @ kt[h])
        for h in range(H):
            out[0, t, h] = scale * (S[h].T @ qt[h])
    return out


for T in (1, 2, 13, 32, 59, 63, 64, 65, 83, 96, 128, 159):
    q = torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16) * 0.1
    k = torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16) * 0.1
    v = torch.randn(1, T, H, V, device=dev, dtype=torch.bfloat16) * 0.1
    g = -torch.rand(1, T, H, device=dev, dtype=torch.float32) * 0.1
    beta = torch.rand(1, T, H, device=dev, dtype=torch.float32)
    cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
    sti = torch.zeros(1, dtype=torch.int32, device=dev)
    # 关键：状态按 [V,K] 布局（与 kernel 内部 h 一致）
    S0 = torch.zeros(1, H, V, K, device=dev, dtype=torch.float32)
    o = chunk_gated_delta_rule_fwd(q, k, v, g, beta, scale, S0, sti, cu, None)[1].float()
    torch.musa.synchronize()
    r = ref(q, k, v, g, beta, T)
    rel = float((o - r).abs().max() / r.abs().max())
    print(f"T={T:4d}: rel={rel:.3e} {'OK' if rel < 3e-2 else 'XX 错'}", flush=True)
