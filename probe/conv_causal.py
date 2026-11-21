"""causal_conv1d 的因果性测试（严格同一张量切片）。"""
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn  # noqa: E402

torch.manual_seed(0)
D = 10240          # conv1d.weight 第一维
W = 4              # kernel size
T = 56
N = 51
x_full = torch.randn(D, T, device="musa", dtype=torch.bfloat16) * 0.5
weight = torch.randn(D, W, device="musa", dtype=torch.bfloat16) * 0.3
bias = torch.randn(D, device="musa", dtype=torch.bfloat16) * 0.1


def run(x):
    t = x.shape[1]
    qsl = torch.tensor([0, t], dtype=torch.int32, device="musa")
    states = torch.zeros(1, D, W, device="musa", dtype=torch.bfloat16)
    has_init = torch.zeros(1, dtype=torch.bool, device="musa")
    return causal_conv1d_fn(
        x, weight, bias, states, qsl, [t], None, has_init, "silu"
    )


full = run(x_full)
part = run(x_full[:, :N].contiguous())
print("full", tuple(full.shape), "part", tuple(part.shape))
d = float((full[:, :N].float() - part.float()).abs().max())
s = float(full[:, :N].abs().max())
print(f"前 {N} 列最大差 = {d:.4e}   (幅值 max={s:.4e})")
print("因果性:", "✓ 一致" if d <= 1e-2 * max(s, 1e-12) else "✗ 违反")
