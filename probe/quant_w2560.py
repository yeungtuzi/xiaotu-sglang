"""测生产 a1 形状（宽 2560）在各行数下的因果性。"""
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

from sglang.kernels.ops.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_8bit,
)

GS, W, T0 = 128, 2560, 128
print(f"width={W} groups={W//GS}")
torch.manual_seed(0)
base = torch.randn(T0, W, device="musa", dtype=torch.bfloat16)


def run(x, fuse):
    return sglang_per_token_group_quant_8bit(
        x=x, dst_dtype=torch.float8_e4m3fn, group_size=GS,
        fuse_silu_and_mul=fuse, enable_v2=True)


for fuse in (False, True):
    q0, s0 = run(base, fuse)
    for total in (256, 512, 540, 1024, 4096, 65661):
        full = torch.randn(total, W, device="musa", dtype=torch.bfloat16)
        full[:T0] = base
        q1, s1 = run(full, fuse)
        d = float((q0.float() - q1[:T0].float()).abs().max())
        ds = float((s0 - s1[:T0]).abs().max())
        print(f"  fuse={fuse} total={total:6d}: 输出差={d:.4e} scale差={ds:.4e} "
              f"{'✓' if d == 0.0 and ds == 0.0 else '✗'}")
