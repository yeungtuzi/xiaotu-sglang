"""烟雾测试：在 MUSA 上跑 vLLM 的可移植 sparse-MLA Triton 内核，并与 torch 参考对拍。

只测 bf16 的 `accumulate_indexed_sparse_mla_attention_chunk`（预填路径的累加式注意力）。
"""
import sys
sys.path.insert(0, "/h/shim")
import torch
from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
    accumulate_indexed_sparse_mla_attention_chunk,
)

torch.manual_seed(0)
dev = "musa"
T, H, D = 4, 2, 512
N, C = 2048, 128
lens = torch.tensor([128, 96, 64, 32], dtype=torch.int32, device=dev)

q = torch.randn(T, H, D, device=dev, dtype=torch.bfloat16) * 0.1
kv = torch.randn(N, D, device=dev, dtype=torch.bfloat16) * 0.1
idx = torch.randint(0, N, (T, C), dtype=torch.int32, device=dev)
# 让超出 lens 的位置无效（内核按 lens 截断）
scale = 1.0 / (D ** 0.5)

max_score = torch.full((T, H), float("-inf"), device=dev, dtype=torch.float32)
denom = torch.zeros(T, H, device=dev, dtype=torch.float32)
acc = torch.zeros(T, H, D, device=dev, dtype=torch.float32)

accumulate_indexed_sparse_mla_attention_chunk(
    q, kv, idx, lens, scale, max_score, denom, acc, 0
)
out = acc / denom.unsqueeze(-1)

# torch 参考
ref = torch.zeros_like(out)
for t in range(T):
    ids = idx[t, : lens[t].item()].long()
    k = kv[ids].float()                       # [L, D]
    v = kv[ids].float()
    for h in range(H):
        s = (q[t, h].float() @ k.T) * scale   # [L]
        p = torch.softmax(s, dim=-1)
        ref[t, h] = p @ v

err = (out - ref).abs().max().item()
rel = err / ref.abs().max().item()
print(f"max_abs_err={err:.5f}  rel={rel:.5f}")
print("PASS" if rel < 5e-2 else "FAIL")
