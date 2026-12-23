"""精确场景：同一份 cache1 前置行，总行数不同（含 padding），测融合/非融合量化的因果性。"""
import glob
import re
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

from sglang.kernels.ops.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_8bit,
)

P = "/home/mccuseradmin/s5000/probe"
fs = sorted(glob.glob(f"{P}/fem_51_*.pt"), key=lambda f: int(re.search(r"_(\d+)\.pt$", f).group(1)))
c1 = torch.load(fs[0])["cache1"].to("musa").to(torch.bfloat16)     # [510, 640]
print("cache1", tuple(c1.shape))

for total in (510, 540, 65661):
    if total == 510:
        x = c1
    else:
        pad = torch.empty(total - 510, c1.shape[1], dtype=torch.bfloat16, device="musa")
        pad.normal_()          # 模拟未初始化 padding 行（随机垃圾）
        x = torch.cat([c1, pad], 0)
    q, s = sglang_per_token_group_quant_8bit(
        x=x, dst_dtype=torch.float8_e4m3fn, group_size=128,
        fuse_silu_and_mul=True, enable_v2=False,
    )
    if total == 510:
        ref_q, ref_s = q[:510].clone(), s[:510].clone()
        print(f"total={total:6d}: 基准")
    else:
        d = float((q[:510].float() - ref_q.float()).abs().max())
        ds = float((s[:510] - ref_s).abs().max())
        mag = float(ref_q[:510].float().abs().max())
        print(f"total={total:6d}: 输出差={d:.4e} (幅值 {mag:.4e})  scale差={ds:.4e}  "
              f"{'✓ 因果' if d <= 1e-3*max(mag,1e-12) and ds <= 1e-6 else '✗ 非因果'}")
