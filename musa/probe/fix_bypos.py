"""down GEMM 的激活按位置索引：加 BY_POS 开关。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/qfnmx_moe_prefill.py"
s = open(p).read()
s = s.replace(
    "    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NP: tl.constexpr,\n"
    "    W_E, W_N, S_E, S_N,\n",
    "    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NP: tl.constexpr,\n"
    "    BY_POS: tl.constexpr, W_E, W_N, S_E, S_N,\n",
)
s = s.replace(
    "    tok = rows_s // TOPK",
    "    arow = tl.where(BY_POS, pos, rows_s // TOPK)",
)
s = s.replace(
    "        a = tl.load(A + tok[:, None] * K + k0 + tl.arange(0, BK)[None, :],",
    "        a = tl.load(A + arow[:, None] * K + k0 + tl.arange(0, BK)[None, :],",
)
s = s.replace(
    "        H, N2, TOPK, BM, BN, BK, P,\n",
    "        H, N2, TOPK, BM, BN, BK, P, False,\n",
)
s = s.replace(
    "        I, H, TOPK, BM, BN, BK, P,\n",
    "        I, H, TOPK, BM, BN, BK, P, True,\n",
)
ast.parse(s)
open(p, "w").write(s)
print("BY_POS added")
