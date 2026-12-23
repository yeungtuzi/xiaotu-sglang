"""block-FP8 GEMM（prefill 用大 M）在 M 跨 128 tile 时是否正确。"""
import sys

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.srt.layers.quantization.fp8_kernel import w8a8_block_fp8_matmul  # noqa: E402

dev = "musa"
torch.manual_seed(0)
K, N = 2560, 256
BLK = 128
Bs = (torch.rand(N // BLK, K // BLK, device=dev, dtype=torch.float32) * 0.02 + 0.001)
B = (torch.randn(N, K, device=dev) / Bs.repeat_interleave(BLK, 0).repeat_interleave(BLK, 1).sqrt()).to(torch.float8_e4m3fn)

for M in (32, 64, 65, 128, 129, 256):
    As = (torch.rand((M + BLK - 1) // BLK, K // BLK, device=dev, dtype=torch.float32) * 0.02 + 0.001)
    A = (torch.randn(M, K, device=dev) / As.repeat_interleave(BLK, 0)[:M].repeat_interleave(BLK, 1).sqrt()).to(torch.float8_e4m3fn)
    out = w8a8_block_fp8_matmul(A, B, As, Bs, [BLK, BLK], torch.bfloat16)
    torch.musa.synchronize()
    # 参考：反量化后 fp32 matmul
    Af = A.float() * As.repeat_interleave(BLK, 0)[:M].repeat_interleave(BLK, 1)
    Bf = B.float() * Bs.repeat_interleave(BLK, 0).repeat_interleave(BLK, 1)
    ref = Af @ Bf.T
    rel = float((out.float() - ref).abs().max() / ref.abs().max())
    print(f"M={M:4d}: rel={rel:.3e} {'OK' if rel < 5e-2 else 'XX 错'}", flush=True)
