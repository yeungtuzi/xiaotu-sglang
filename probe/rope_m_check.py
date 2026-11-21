"""RoPE 在 M>1（prefill）与逐个 token（decode）下是否一致。"""
import sys

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.srt.layers.rotary_embedding import get_rope  # noqa: E402

dev = "musa"
torch.manual_seed(0)
H, HKV, D, RD = 24, 2, 256, 64
rope = get_rope(head_size=D, rotary_dim=RD, max_position=262144, base=10000,
                is_neox_style=True, dtype=torch.bfloat16)

M = 16
q = torch.randn(M, H, D, device=dev, dtype=torch.bfloat16)
k = torch.randn(M, HKV, D, device=dev, dtype=torch.bfloat16)
pos = torch.arange(M, device=dev, dtype=torch.int64)

qb, kb = rope(pos, q, k)
torch.musa.synchronize()
qs, ks = [], []
for i in range(M):
    a, b = rope(pos[i:i + 1], q[i:i + 1], k[i:i + 1])
    qs.append(a)
    ks.append(b)
q1 = torch.cat(qs, 0)
k1 = torch.cat(ks, 0)
rel_q = float((qb.float() - q1.float()).abs().max() / q1.float().abs().max())
rel_k = float((kb.float() - k1.float()).abs().max() / k1.float().abs().max())
print(f"q: 批量 vs 逐个 rel={rel_q:.3e}   k: rel={rel_k:.3e}")
print("结论:", "一致 OK" if max(rel_q, rel_k) < 1e-2 else "XX 不一致（RoPE 在 M>1 时错）")
# 顺带检查：批量结果里第 i 行是否等于"用位置 i 旋转第 i 行"
q2 = rope(pos[:1] * 0 + 5, q[5:6], k[5:6])
r5 = float((qb[5:6].float() - q2[0].float()).abs().max() / q2[0].float().abs().max())
print(f"批量第5行 vs 单独用 pos=5 旋转: rel={r5:.3e}")
