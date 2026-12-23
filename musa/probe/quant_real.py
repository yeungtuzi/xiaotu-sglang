"""用真实 cache1 测 MUSA 融合 silu+quant 的因果性。"""
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

from sglang.kernels.ops.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_8bit,
)

P = "/home/mccuseradmin/s5000/probe"
A = torch.load(f"{P}/fem_51_49.pt")["cache1"]   # [510, 1280] 真实 layer0 GEMM1 输出
B = torch.load(f"{P}/fem_54_97.pt")["cache1"]   # [540, 1280]
print("cache1:", tuple(A.shape), tuple(B.shape))


def run(x):
    return sglang_per_token_group_quant_8bit(
        x=x.to("musa").to(torch.bfloat16), dst_dtype=torch.float8_e4m3fn,
        group_size=128, fuse_silu_and_mul=True, enable_v2=True,
    )


qa, sa = run(A)
qb, sb = run(B)
n = A.shape[0]
d = float((qa[:n].float() - qb[:n].float()).abs().max())
s = float(qa[:n].float().abs().max())
ds = float((sa[:n] - sb[:n]).abs().max())
print(f"输出前 {n} 行最大差 = {d:.4e}  (幅值 {s:.4e})")
print(f"scale 前 {n} 行最大差 = {ds:.4e}")
print("判定:", "因果 ✓（问题不在 act+quant 本身）" if d <= 1e-3 * max(s, 1e-12) and ds <= 1e-6
      else "非因果 ✗ ⇒ 融合 kernel 依赖批大小")

# 再测一次：故意加未初始化垃圾行（模拟生产的 padding 行）
pad = torch.empty(65151, A.shape[1], dtype=torch.bfloat16, device="musa").normal_()
C = torch.cat([A.to("musa").to(torch.bfloat16), pad], 0)
qc, sc = run(C)
d2 = float((qa[:n].float() - qc[:n].float()).abs().max())
ds2 = float((sa[:n] - sc[:n]).abs().max())
print(f"\n加 65151 行垃圾后：输出差 = {d2:.4e}  scale 差 = {ds2:.4e}")
print("判定:", "padding 行无影响 ✓" if d2 <= 1e-3 * max(s, 1e-12) and ds2 <= 1e-6
      else "✗ padding 行会污染前面结果（根因！）")
