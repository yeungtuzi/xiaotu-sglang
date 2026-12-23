"""验证 host_gather 内核：bf16 表 / fp8 表 + per-row scale。"""
import torch

from sglang.srt.layers.quantization.host_gather import host_embedding_gather

dev = "musa"
rows, D = 4096, 320
idx = torch.randint(0, rows, (8,), device=dev)

# bf16 主机表
w_bf16 = torch.randn(rows, D, dtype=torch.bfloat16).pin_memory()
out = host_embedding_gather(w_bf16, idx, None)
ref = w_bf16[idx.cpu()].to(dev).to(torch.bfloat16)
print("bf16 host gather max_err:", (out.float() - ref.float()).abs().max().item(), flush=True)

# fp8 主机表 + 每行 scale
q = (torch.randn(rows, D) * 2).to(torch.float8_e4m3fn)
w_fp8 = q.pin_memory()
sc = torch.rand(rows, dtype=torch.float32).pin_memory()
out2 = host_embedding_gather(w_fp8, idx, sc)
ref2 = (q.float() * sc[:, None])[idx.cpu()].to(dev).to(torch.bfloat16)
print("fp8 host gather max_err:", (out2.float() - ref2.float()).abs().max().item(), flush=True)
