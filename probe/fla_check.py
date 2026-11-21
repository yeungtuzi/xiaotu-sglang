"""FLA chunked gated-delta-rule 正确性检查：T=64（单 chunk）vs T=128（跨 chunk）。"""
import sys

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule_fwd  # noqa: E402

dev = "musa"
torch.manual_seed(0)
H, K, V = 2, 16, 16
scale = 1.0 / (K ** 0.5)


def make(T):
    q = torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16) * 0.1
    k = torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16) * 0.1
    v = torch.randn(1, T, H, V, device=dev, dtype=torch.bfloat16) * 0.1
    g = -torch.rand(1, T, H, device=dev, dtype=torch.float32) * 0.1
    beta = torch.rand(1, T, H, device=dev, dtype=torch.float32)
    return q, k, v, g, beta


def ref(q, k, v, g, beta, T):
    """逐步 recurrent 参考：S_t = exp(g_t) S_{t-1} + beta_t k_t (v_t - S_{t-1}^T k_t)"""
    S = torch.zeros(H, K, V, device=dev, dtype=torch.float32)
    out = torch.zeros(1, T, H, V, device=dev, dtype=torch.float32)
    for t in range(T):
        gt = g[0, t].float()
        bt = beta[0, t].float()
        kt = k[0, t].float()
        vt = v[0, t].float()
        qt = q[0, t].float()
        S = S * gt.exp()[:, None, None]
        for h in range(H):
            pred = S[h].T @ kt[h]                       # [V]
            S[h] = S[h] + bt[h] * torch.outer(kt[h], vt[h] - pred)
        for h in range(H):
            out[0, t, h] = scale * (S[h].T @ qt[h])
    return out


for T in (64, 96, 128):
    q, k, v, g, beta = make(T)
    cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
    st = torch.zeros(1, H, K, V, device=dev, dtype=torch.float32)
    sti = torch.zeros(1, dtype=torch.int32, device=dev)
    o = chunk_gated_delta_rule_fwd(q, k, v, g, beta, scale, st, sti, cu, None)[1]
    torch.musa.synchronize()
    r = ref(q, k, v, g, beta, T)
    # 只看前 64 行（单 chunk 区）与后段（跨 chunk 区）分别算误差
    e1 = float((o[0, :64].float() - r[0, :64]).abs().max() / r[0, :64].abs().max())
    e2 = float((o[0, 64:].float() - r[0, 64:]).abs().max() / r[0, 64:].abs().max()) if T > 64 else 0.0
    print(f"T={T:4d}: 前64行 rel={e1:.3e}  后段 rel={e2:.3e} "
          f"{'OK' if max(e1, e2) < 3e-2 else 'XX 错'}", flush=True)
