"""sglang_per_token_group_quant_8bit(fuse_silu_and_mul=True) 的因果性。"""
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

from sglang.kernels.ops.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_8bit,
)

T, N = 54, 640          # N = moe_intermediate_size
N2 = N * 2
NN = 51
GS = 128
torch.manual_seed(0)
x = torch.randn(T, N2, device="musa", dtype=torch.bfloat16) * 0.5


def run(a):
    return sglang_per_token_group_quant_8bit(
        x=a, dst_dtype=torch.float8_e4m3fn, group_size=GS,
        fuse_silu_and_mul=True, enable_v2=True,
    )


full = run(x)
part = run(x[:NN].contiguous())
print("返回类型:", type(full).__name__, "长度", len(full) if isinstance(full, (tuple, list)) else "-")
f = full if isinstance(full, (tuple, list)) else (full,)
p = part if isinstance(part, (tuple, list)) else (part,)
for i, (a, b) in enumerate(zip(f, p)):
    if not hasattr(a, "shape"):
        continue
    print(f"  分量{i}: shape={tuple(a.shape)} dtype={a.dtype}")
    if a.shape[0] == T:
        d = float((a[:NN].float() - b.float()).abs().max())
        s = float(a[:NN].float().abs().max())
        good = d <= 1e-3 * max(s, 1e-12)
        print(f"          前 {NN} 行最大差 = {d:.4e}  幅值={s:.4e}  {'✓ 因果' if good else '✗ 非因果'}")
