"""修 _down_store 的 constexpr 形状问题。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/qfnmx_moe_prefill.py"
s = open(p).read()
s = s.replace(
    "def _down_store(ACC, Y, SORTED, TOPK: tl.constexpr, BM: tl.constexpr):",
    "def _down_store(ACC, Y, SORTED, H: tl.constexpr, TOPK: tl.constexpr,\n"
    "                BM: tl.constexpr, BN: tl.constexpr):",
)
s = s.replace(
    "    cols = pid_n * 64 + tl.arange(0, 64)\n"
    "    v = tl.load(ACC + pos[:, None] * ACC.shape[1] + cols[None, :], mask=valid[:, None], other=0.0)\n"
    "    tl.store(Y + rows[:, None] * Y.shape[1] + cols[None, :], v, mask=valid[:, None])",
    "    cols = pid_n * BN + tl.arange(0, BN)\n"
    "    v = tl.load(ACC + pos[:, None] * H + cols[None, :], mask=valid[:, None], other=0.0)\n"
    "    tl.store(Y + rows[:, None] * H + cols[None, :], v, mask=valid[:, None])",
)
s = s.replace(
    "    _down_store[(nblk, H // 64)](ydown, y, sorted_ids, TOPK, BM)",
    "    _down_store[(nblk, triton.cdiv(H, 64))](ydown, y, sorted_ids, H, TOPK, BM, 64)",
)
ast.parse(s)
open(p, "w").write(s)
print("down_store fixed")
