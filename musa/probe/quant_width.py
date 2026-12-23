"""区分实验：固定 group_size=128，改变宽度 => 改变 subwarps_per_block。"""
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

from sglang.kernels.ops.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_8bit,
)

GS = 128
T0, T1 = 128, 384        # 只用 128 行做基准，避免依赖任何 dump
torch.manual_seed(0)


def run(x):
    return sglang_per_token_group_quant_8bit(
        x=x, dst_dtype=torch.float8_e4m3fn, group_size=GS,
        fuse_silu_and_mul=True, enable_v2=True)


for width in (256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 2048):
    if width % GS:
        continue
    groups = width // GS
    sub = 16 if groups % 16 == 0 else 8 if groups % 8 == 0 else 4 if groups % 4 == 0 else 2 if groups % 2 == 0 else 1
    base = torch.randn(T0, width, device="musa", dtype=torch.bfloat16)
    full = torch.randn(T1, width, device="musa", dtype=torch.bfloat16)
    full[:T0] = base
    # 1) 确定性：同一输入跑两次
    q1, s1 = run(base)
    q2, s2 = run(base)
    det = float((q1.float() - q2.float()).abs().max())
    # 2) 因果性：基准 vs 多行版本的前 T0 行
    q3, s3 = run(full)
    caus = float((q1.float() - q3[:T0].float()).abs().max())
    mag = float(q1.float().abs().max())
    print(f"width={width:5d} groups={groups:3d} subwarps_per_block={sub:2d} "
          f"block={sub*32 if GS==128 else sub*16:3d}  确定性差={det:.3e}  因果差={caus:.3e}  "
          f"{'✓' if det==0.0 and caus==0.0 else '✗'}")
