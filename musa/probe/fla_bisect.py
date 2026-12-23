"""逐级对比 FLA 链的中间量，找出非因果的那一环。"""
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

from sglang.kernels.ops.attention.fla.chunk_delta_h import (  # noqa: E402
    chunk_gated_delta_rule_fwd_h,
)
from sglang.kernels.ops.attention.fla.chunk_o import chunk_fwd_o  # noqa: E402
from sglang.kernels.ops.attention.fla.chunk_scaled_dot_kkt import (  # noqa: E402
    chunk_scaled_dot_kkt_fwd,
)
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum  # noqa: E402
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd  # noqa: E402
from sglang.kernels.ops.attention.fla.solve_tril import solve_tril  # noqa: E402
from sglang.kernels.ops.attention.fla.wy_fast import recompute_w_u_fwd  # noqa: E402

torch.manual_seed(0)
K = V = 128
H = 16
T = 56
N = 51


def make(t):
    q = torch.randn(1, t, H, K, device="musa", dtype=torch.bfloat16) * 0.1
    k = torch.randn(1, t, H, K, device="musa", dtype=torch.bfloat16) * 0.1
    v = torch.randn(1, t, H, V, device="musa", dtype=torch.bfloat16) * 0.1
    g = -torch.rand(1, t, H, device="musa", dtype=torch.float32) * 0.05
    beta = torch.rand(1, t, H, device="musa", dtype=torch.bfloat16)
    return q, k, v, g, beta


def stages(q, k, v, g, beta):
    out = {}
    q, k = l2norm_fwd(q), l2norm_fwd(k)
    out["q"] = q
    out["k"] = k
    gc = chunk_local_cumsum(g, chunk_size=64)
    out["gc"] = gc
    A = chunk_scaled_dot_kkt_fwd(k, beta, g_cumsum=gc)
    out["A_raw"] = A
    Ab = solve_tril(A, output_dtype=torch.bfloat16)
    out["A_tri"] = Ab
    w, u = recompute_w_u_fwd(k, v, beta, gc, Ab, cu_seqlens=None, chunk_indices=None)
    out["w"], out["u"] = w, u
    init = torch.zeros(1, H, V, K, device="musa", dtype=torch.float32)
    idx = torch.zeros(1, dtype=torch.int32, device="musa")
    h, vnew = chunk_gated_delta_rule_fwd_h(
        k, w, u, g=gc, initial_state=init, initial_state_indices=idx
    )
    out["h"], out["vnew"] = h, vnew
    o = chunk_fwd_o(q, k, vnew, h, g=gc, scale=K ** -0.5)
    out["o"] = o
    return out


base = make(T)
full = stages(*base)
part = stages(*(t[:, :N] for t in base))  # 从同一张量切片 ⇒ 前 N 个 token 完全一致
print(f"{'阶段':10s} {'前51行最大差':>14s} {'该张量幅值':>12s}  判定")
for name in ("q", "k", "gc", "A_raw", "A_tri", "w", "u", "vnew", "h", "o"):
    a = full[name]
    b = part[name]
    if a.shape[1] < N:
        print(f"{name:10s} shape 不同 {tuple(a.shape)} vs {tuple(b.shape)}（跨 chunk 量，跳）")
        continue
    d = float((a[:, :N].float() - b[:, :N].float()).abs().max())
    s = float(a[:, :N].abs().max())
    ok = "✓" if d <= 1e-2 * max(s, 1e-12) else "✗ 非因果"
    print(f"{name:10s} {d:14.4e} {s:12.4e}  {ok}")
