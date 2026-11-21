"""测 moe_sum_reduce_triton：num_tokens<=32（decode）与 >32（prefill）是否正确。"""
import sys

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import moe_sum_reduce_triton  # noqa: E402

dev = "musa"
torch.manual_seed(0)
TOPK, H = 10, 2560
factor = 2.5
for T in (1, 8, 32, 33, 64, 128):
    x = (torch.randn(T, TOPK, H, device=dev) * 0.3).to(torch.bfloat16)
    out = torch.zeros(T, H, device=dev, dtype=torch.bfloat16)
    moe_sum_reduce_triton(x, out, factor)
    torch.musa.synchronize()
    ref = x.float().sum(1) * factor
    rel = float((out.float() - ref).abs().max() / ref.abs().max())
    print(f"T={T:4d}: rel={rel:.3e} {'OK' if rel < 5e-2 else 'XX 错'}  "
          f"got[0,0]={float(out[0, 0]):.4f} ref[0,0]={float(ref[0, 0]):.4f}", flush=True)
