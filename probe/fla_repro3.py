"""验证 FLA chunk 内核在 prefill 语义（无初态、非原地更新）下能否编译运行。"""
import traceback

import torch
import torchada  # noqa: F401

import sglang.kernels.ops.attention.fla.chunk_delta_h as m

B, T, H, K, V = 1, 64, 4, 64, 64
dev = "musa"
torch.manual_seed(0)
k = torch.randn(B, T, H, K, device=dev, dtype=torch.bfloat16)
u = torch.randn(B, T, H, V, device=dev, dtype=torch.bfloat16)
w = torch.randn(B, T, H, K, device=dev, dtype=torch.bfloat16)
g = torch.randn(B, T, H, device=dev, dtype=torch.float32)
try:
    h, v_new = m.chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=g, gk=None, initial_state=None, cu_seqlens=None,
        save_new_value=True, inplace_update=False,
    )
    torch.musa.synchronize()
    print(f"OK h={tuple(h.shape)} v_new={tuple(v_new.shape)} finite={bool(torch.isfinite(h).all())}")
except Exception:
    print("\n".join(traceback.format_exc().splitlines()[-6:]))
