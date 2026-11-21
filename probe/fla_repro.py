"""MUSA 上复现 FLA chunk 内核的 None 参数编译失败，并测试替代传参是否可行。"""
import torch
import torchada  # noqa: F401

from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h

dev = "musa"
B, T, H, K, V = 1, 64, 4, 64, 64
torch.manual_seed(0)
k = torch.randn(B, T, H, K, device=dev, dtype=torch.bfloat16)
u = torch.randn(B, T, H, V, device=dev, dtype=torch.bfloat16)
w = torch.randn(B, T, H, K, device=dev, dtype=torch.bfloat16)
g = torch.randn(B, T, H, device=dev, dtype=torch.float32)


def attempt(label, **kw):
    try:
        h, v_new = chunk_gated_delta_rule_fwd_h(k=k, w=w, u=u, g=g, gk=kw.get("gk"),
                                                initial_state=None, cu_seqlens=None,
                                                save_new_value=True,
                                                track_state=kw.get("track_state"),
                                                track_chunk_idx=kw.get("track_chunk_idx"))
        torch.musa.synchronize()
        print(f"{label}: OK h={tuple(h.shape)} v_new={tuple(v_new.shape)}")
        return True
    except Exception as e:
        msg = str(e).splitlines()
        print(f"{label}: FAIL {type(e).__name__}: {msg[-1][:120]}")
        return False


attempt("gk=None track=None")
attempt("gk=k track=None", gk=k)
attempt("gk=None track=h-like", track_state=torch.zeros(B, 4, H, V, K, device=dev, dtype=torch.float32),
        track_chunk_idx=torch.zeros(B, device=dev, dtype=torch.int32))
