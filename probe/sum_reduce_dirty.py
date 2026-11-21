"""moe_sum_reduce_triton 是否覆盖写（还是累加到脏 buffer）。"""
import sys

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import moe_sum_reduce_triton  # noqa: E402

dev = "musa"
torch.manual_seed(0)
TOPK, H, factor = 10, 2560, 2.5
for T in (33, 64):
    x = (torch.randn(T, TOPK, H, device=dev) * 0.3).to(torch.bfloat16)
    ref = x.float().sum(1) * factor
    for tag, init in (("零初始化", 0.0), ("脏数据 7.0", 7.0)):
        out = torch.full((T, H), init, device=dev, dtype=torch.bfloat16)
        moe_sum_reduce_triton(x, out, factor)
        torch.musa.synchronize()
        rel = float((out.float() - ref).abs().max() / ref.abs().max())
        print(f"T={T:3d} {tag}: rel={rel:.3e} {'OK' if rel < 5e-2 else 'XX 错'}  "
              f"got[0,0]={float(out[0, 0]):.4f} ref[0,0]={float(ref[0, 0]):.4f}", flush=True)
