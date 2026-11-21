"""扫描总行数，找出量化输出开始错位的阈值。"""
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
c1 = torch.load(fs[0])["cache1"].to("musa").to(torch.bfloat16)   # [510, 640]
print("cache1", tuple(c1.shape))


def run(x):
    q, s = sglang_per_token_group_quant_8bit(
        x=x, dst_dtype=torch.float8_e4m3fn, group_size=128,
        fuse_silu_and_mul=True, enable_v2=True)
    return q, s


ref_q, ref_s = run(c1)
mag = float(ref_q.float().abs().max())
print(f"基准幅值={mag:.4e}  scale形状={tuple(ref_s.shape)}")

for total in (128, 129, 200, 256, 300, 384, 500, 510, 512, 540, 1024, 2048, 4096, 16384, 32768, 65535, 65536, 65661):
    if total <= 510:
        x = c1[:total].contiguous()
        q, s = run(x)
        d = float((q.float() - ref_q[:total].float()).abs().max())
        ds = float((s - ref_s[:total]).abs().max())
    else:
        pad = torch.empty(total - 510, c1.shape[1], dtype=torch.bfloat16, device="musa").normal_()
        q, s = run(torch.cat([c1, pad], 0))
        d = float((q[:510].float() - ref_q.float()).abs().max())
        ds = float((s[:510] - ref_s).abs().max())
    ok = (d <= 1e-3 * max(mag, 1e-12)) and (ds <= 1e-6)
    print(f"total={total:6d}: 输出差={d:12.4e}  scale差={ds:12.4e}  {'✓' if ok else '✗ 错位'}")
