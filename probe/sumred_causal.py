"""moe_sum_reduce_triton 的因果性：同一张量切片、不同行数。"""
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (  # noqa: E402
    moe_sum_reduce_triton,
)

T, K, D = 54, 10, 2560
N = 51
torch.manual_seed(0)
x = torch.randn(T, K, D, device="musa", dtype=torch.float32) * 0.05


def run(a):
    out = torch.empty(a.shape[0], a.shape[2], device="musa", dtype=a.dtype)
    moe_sum_reduce_triton(a, out, 1.0)
    return out


full = run(x)
part = run(x[:N].contiguous())
d = float((full[:N] - part).abs().max())
s = float(full[:N].abs().max())
print(f"全长 {T} vs 前 {N}：最大差 = {d:.4e}  (幅值 max={s:.4e})")
print("因果性:", "✓ 一致" if d <= 1e-3 * max(s, 1e-12) else "✗ 违反")

# 顺带：与 torch 参考比对
ref = (x * torch.tensor([1.0] + [0.0] * (K - 1), device="musa")).sum(1)
print(f"与 torch(取第0个专家) 的最大差 = {float((full - ref).abs().max()):.4e}")
