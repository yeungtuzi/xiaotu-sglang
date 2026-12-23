"""同调用配对验证（非融合路径：act_and_mul 后再量化）。"""
import glob
import re
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

P = "/home/mccuseradmin/s5000/probe"


def idx(f):
    return int(re.search(r"_(\d+)\.pt$", f).group(1))


fem = {idx(f): f for f in glob.glob(f"{P}/fem_51_*.pt")}
fec2 = {idx(f): f for f in glob.glob(f"{P}/fec2_51_*.pt")}
n = sorted(set(fem) & set(fec2))[0]
c1 = torch.load(fem[n])["cache1"]
c2 = torch.load(fec2[n])["cache2"]
print(f"配对 {n}: cache1 {tuple(c1.shape)}  cache2 {tuple(c2.shape)}")

x = c1.to("musa").to(torch.bfloat16)
half = x.shape[1] // 2
a, b = x[:, :half], x[:, half:]
act = (a * torch.nn.functional.silu(b)).to(torch.bfloat16)     # silu_and_mul(gate, up)
print("act", tuple(act.shape))

from sglang.kernels.ops.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_8bit,
)

q, s = sglang_per_token_group_quant_8bit(
    x=act, dst_dtype=torch.float8_e4m3fn, group_size=128,
    fuse_silu_and_mul=False, enable_v2=True,
)
qq = q[: c2.shape[0]].float()
d = float((qq - c2.to("musa").float()).abs().max())
print(f"复算 vs 生产 cache2 最大差 = {d:.4e}  幅值={float(c2.abs().max()):.4e}")
print("判定:", "✓ 一致 ⇒ cache2 = quant(act(cache1))，行序假设成立"
      if d <= 2e-2 * max(float(c2.abs().max()), 1e-9) else "✗ 仍不一致")

# 反向顺序也试一次（b 在前）
act2 = (b * torch.nn.functional.silu(a)).to(torch.bfloat16)
q2, _ = sglang_per_token_group_quant_8bit(
    x=act2, dst_dtype=torch.float8_e4m3fn, group_size=128,
    fuse_silu_and_mul=False, enable_v2=True,
)
d2 = float((q2[: c2.shape[0]].float() - c2.to("musa").float()).abs().max())
print(f"换成 (up*silu(gate)) 顺序：差 = {d2:.4e}")
