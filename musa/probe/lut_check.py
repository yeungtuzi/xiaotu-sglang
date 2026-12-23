"""核对 kernel 用的 MXFP4 LUT 与树里 torch 参考的 e2m1 表是否一致。"""
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

from sglang.kernels.ops.moe.fused_moe_triton_kernels import _mxfp4_lut  # noqa: E402

lut = _mxfp4_lut("musa").float().cpu()
print("kernel LUT (16):", [round(float(v), 6) for v in lut])

# 标准 OCP MX FP4 (e2m1) 正半轴：0, 0.5, 1, 1.5, 2, 3, 4, 6
pos = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
expect = pos + [-v for v in pos]
print("标准 e2m1 (16):", expect)

ok = all(abs(float(lut[i]) - expect[i]) < 1e-6 for i in range(16))
print("判定:", "✓ 与标准 e2m1 完全一致" if ok else "✗ 不一致（下面列出差异）")
if not ok:
    for i in range(16):
        if abs(float(lut[i]) - expect[i]) >= 1e-6:
            print(f"  LUT[{i}] = {float(lut[i])!r}   期望 {expect[i]}")
