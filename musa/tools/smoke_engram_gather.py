"""复现 Triton-MUSA 在 engram_gather 上的 fp8 cast 崩溃（Round 18 定位用）。"""
import torch
from sglang.kernels.ops.embeddings.engram_gather import engram_gather

dev = "musa"
torch.manual_seed(0)
R, DIM, BLK = 128, 256, 32
n = 8

w = (torch.randn(R, DIM, device=dev) * 0.5).to(torch.float8_e4m3fn)
sc = torch.full((R, DIM // BLK), 127, dtype=torch.uint8, device=dev)
ids = torch.randint(0, R, (n,), dtype=torch.int32, device=dev)
out = torch.zeros(n, DIM, dtype=torch.bfloat16, device=dev)

print("启动 engram_gather …", flush=True)
engram_gather(w.data_ptr(), sc.data_ptr(), ids, out, DIM, BLK, 0, R, False, False)
torch.musa.synchronize()
print("OK，out[0,:4] =", out[0, :4].tolist())
ref = w[ids.long()].float() * (2.0 ** (sc[ids.long()] - 127)).repeat_interleave(BLK, dim=-1)
print("max_err =", (out.float() - ref).abs().max().item())
