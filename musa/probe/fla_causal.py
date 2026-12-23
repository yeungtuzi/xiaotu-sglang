"""因果性测试：FLA chunked gated-delta-rule 的短前缀结果是否与全长一致。"""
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
K = 128
V = 128
H = 16
T = 56


def make(t):
    q = torch.randn(1, t, H, K, device="musa", dtype=torch.bfloat16) * 0.1
    k = torch.randn(1, t, H, K, device="musa", dtype=torch.bfloat16) * 0.1
    v = torch.randn(1, t, H, V, device="musa", dtype=torch.bfloat16) * 0.1
    g = -torch.rand(1, t, H, device="musa", dtype=torch.float32) * 0.05
    beta = torch.rand(1, t, H, device="musa", dtype=torch.bfloat16)
    return q, k, v, g, beta


def run(q, k, v, g, beta):
    q, k = l2norm_fwd(q), l2norm_fwd(k)
    gc = chunk_local_cumsum(g, chunk_size=64)
    A = chunk_scaled_dot_kkt_fwd(k, beta, g_cumsum=gc)
    A = solve_tril(A, output_dtype=torch.bfloat16)
    w, u = recompute_w_u_fwd(k, v, beta, gc, A, cu_seqlens=None, chunk_indices=None)
    init = torch.zeros(1, H, V, K, device="musa", dtype=torch.float32)
    idx = torch.zeros(1, dtype=torch.int32, device="musa")
    h, vnew = chunk_gated_delta_rule_fwd_h(k, w, u, g=gc, initial_state=init, initial_state_indices=idx)
    o = chunk_fwd_o(q, k, vnew, h, g=gc, scale=K ** -0.5)
    return o


full = run(*make(T))
n = 51
part = run(*make(n))  # 同一 seed ⇒ 前 n 个 token 的输入与全长版本完全一致
d = float((full[:, :n].float() - part.float()).abs().max())
scale = float(full.abs().max())
print(f"全长 {T} vs 前 {n}：输出最大差 = {d:.4e}   (输出幅值 max={scale:.4e})")
print("因果性:", "✓ 一致" if d < 1e-2 * max(scale, 1e-9) else "✗ 违反")
