"""烟雾测试④：两段结果 + attention sink 的合并内核（DSv4 解码"窗口 + top-k"合并）在 MUSA 上对拍。"""
import sys
sys.path.insert(0, "/h/shim")
import torch
from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
    merge_two_sparse_mla_subsets_with_sink,
)

torch.manual_seed(2)
dev = "musa"
T, H, D = 4, 2, 512

out0 = torch.randn(T, H, D, device=dev, dtype=torch.float32) * 0.3
out1 = torch.randn(T, H, D, device=dev, dtype=torch.float32) * 0.3
lse0 = torch.randn(T, H, device=dev, dtype=torch.float32)
lse1 = torch.randn(T, H, device=dev, dtype=torch.float32)
sink = torch.randn(H, device=dev, dtype=torch.float32) * 0.5
out = torch.zeros(T, H, D, device=dev, dtype=torch.float32)

merge_two_sparse_mla_subsets_with_sink(out0, lse0, out1, lse1, sink, out)

# torch 参考：lse 为 log-sum-exp；sink 参与 softmax 分母（logits 多一项 sink）
def ref_merge(o0, l0, o1, l1, sk):
    m = torch.maximum(torch.maximum(l0, l1), sk.unsqueeze(0))
    w0 = torch.exp(l0 - m)
    w1 = torch.exp(l1 - m)
    ws = torch.exp(sk.unsqueeze(0) - m)
    num = o0 * w0.unsqueeze(-1) + o1 * w1.unsqueeze(-1)
    return num / (w0 + w1 + ws).unsqueeze(-1)

ref = ref_merge(out0, lse0, out1, lse1, sink)
err = (out - ref).abs().max().item()
rel = err / ref.abs().max().item()
print(f"max_abs_err={err:.5f}  rel={rel:.5f}")
print("PASS" if rel < 5e-2 else "FAIL")
