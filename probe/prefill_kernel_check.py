"""验证 _sparse_gqa_prefill 在 T 跨过 64 时是否算错（稠密因果 indices vs torch 参考）。"""
import sys

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.srt.layers.attention.qsa import sparse_attn as SA  # noqa: E402

dev = "musa"
torch.manual_seed(0)
G, D = 12, 256
scale = 1.0 / (D ** 0.5)
SA._MUSA_CONFIGS = [(float("inf"), (64, 4, 2))]      # 固定用当前服务的配置

for T in (16, 32, 48, 63, 64, 65, 80, 128):
    q = (torch.randn(T, G, D, device=dev) * 0.2).to(torch.bfloat16)
    k = (torch.randn(T, 1, D, device=dev) * 0.2).to(torch.bfloat16)
    v = (torch.randn(T, 1, D, device=dev) * 0.2).to(torch.bfloat16)
    # indices：行 i 选中 0..i（稠密因果），padding -1
    idx = torch.full((T, T), -1, dtype=torch.int32, device=dev)
    for i in range(T):
        idx[i, : i + 1] = torch.arange(i + 1, device=dev, dtype=torch.int32)
    cu = torch.tensor([0, T], dtype=torch.int32, device=dev)

    out = SA.sparse_gqa_fwd_interface_triton(q, k, v, T, idx, cu, scale)
    torch.musa.synchronize()

    # torch 参考（因果掩码全注意力）
    qf, kf, vf = q.float(), k[:, 0, :].float(), v[:, 0, :].float()
    s = torch.einsum("tgd,ud->tgu", qf, kf) * scale
    mask = torch.tril(torch.ones(T, T, device=dev, dtype=torch.bool))
    s = s.masked_fill(~mask[:, None, :], -float("inf"))
    p = torch.softmax(s, -1)
    ref = torch.einsum("tgu,ud->tgd", p, vf)

    rel = float((out.float() - ref).abs().max() / ref.abs().max())
    print(f"T={T:4d}: rel={rel:.3e} {'OK' if rel < 1e-2 else 'XX 错'}", flush=True)
