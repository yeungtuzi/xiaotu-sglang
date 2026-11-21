"""打印 FLA 内核编译错误的完整源码位置。"""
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
    m.chunk_gated_delta_rule_fwd_h(k=k, w=w, u=u, g=g, gk=None, initial_state=None,
                                   cu_seqlens=None, save_new_value=True)
except Exception:
    txt = traceback.format_exc().splitlines()
    print("\n".join(txt[-28:]))
