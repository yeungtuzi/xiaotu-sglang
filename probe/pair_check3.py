"""同调用配对验证 v3：group_size=64，试两种 gate/up 顺序。"""
import glob
import re
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from sglang.kernels.ops.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_8bit,
)

P = "/home/mccuseradmin/s5000/probe"


def idx(f):
    return int(re.search(r"_(\d+)\.pt$", f).group(1))


fem = {idx(f): f for f in glob.glob(f"{P}/fem_51_*.pt")}
fec2 = {idx(f): f for f in glob.glob(f"{P}/fec2_51_*.pt")}
n = sorted(set(fem) & set(fec2))[0]
c1 = torch.load(fem[n])["cache1"]
c2 = torch.load(fec2[n])["cache2"].float().to("musa")
tgt_max = float(c2.abs().max())
x = c1.to("musa").to(torch.bfloat16)
half = x.shape[1] // 2

for gs in (64, 32, 128):
    if (half % gs) != 0:
        print(f"group_size={gs}: 不能整除 {half}，跳过"); continue
    for name, act in (("gate*silu(up)", x[:, half:] * F.silu(x[:, :half])),
                      ("up*silu(gate)", x[:, :half] * F.silu(x[:, half:]))):
        try:
            q, s = sglang_per_token_group_quant_8bit(
                x=act.to(torch.bfloat16), dst_dtype=torch.float8_e4m3fn,
                group_size=gs, fuse_silu_and_mul=False, enable_v2=True)
        except Exception as e:
            print(f"gs={gs} {name}: 调用失败 {type(e).__name__}"); continue
        d = float((q.float() - c2[: q.shape[0]]).abs().max())
        print(f"gs={gs:3d} {name:16s}: 差={d:.4e}  幅值={tgt_max:.4e}  "
              f"{'✓ 匹配' if d <= 2e-2 * max(tgt_max, 1e-9) else ''}")
