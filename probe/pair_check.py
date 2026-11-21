"""同一调用内的 cache1 与 cache2 关系验证。"""
import glob
import re
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

from sglang.kernels.ops.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_8bit,
)

P = "/home/mccuseradmin/s5000/probe"


def idx(f):
    return int(re.search(r"_(\d+)\.pt$", f).group(1))


fem = {idx(f): f for f in glob.glob(f"{P}/fem_51_*.pt")}
fec2 = {idx(f): f for f in glob.glob(f"{P}/fec2_51_*.pt")}
common = sorted(set(fem) & set(fec2))
print(f"fem 共 {len(fem)} 个, fec2 共 {len(fec2)} 个, 同调用配对 {len(common)} 个")
if not common:
    raise SystemExit("无同调用配对")
n = common[0]
print("使用配对计数器:", n, "=", fem[n].split('/')[-1], fec2[n].split('/')[-1])
c1 = torch.load(fem[n])["cache1"]
c2 = torch.load(fec2[n])["cache2"]
nt = torch.load(fem[n])["num_tokens"]
tk = torch.load(fem[n])["topk"]
print("cache1", tuple(c1.shape), " cache2", tuple(c2.shape), " num_tokens", nt, " topk", tk)

# 用生产参数复算 cache2
q, s = sglang_per_token_group_quant_8bit(
    x=c1.to("musa").to(torch.bfloat16), dst_dtype=torch.float8_e4m3fn,
    group_size=128, fuse_silu_and_mul=True, enable_v2=True,
)
qq = q[: c2.shape[0]]
d = float((qq.float() - c2.to("musa").float()).abs().max())
print(f"\n复算 cache2 与生产 cache2 的最大差 = {d:.4e}  幅值={float(c2.abs().max()):.4e}")
print("判定:", "✓ 一致 ⇒ cache2 就是 quant(act(cache1))，行序与我的假设一致"
      if d <= 1e-2 * max(float(c2.abs().max()), 1e-9) else "✗ 不一致 ⇒ 行序/时机假设错误")

# 也检查 cache2 是否只是 fp8 承载
print("cache2 dtype:", c2.dtype, " cache1 dtype:", c1.dtype)
