"""sentinel 判断改为 rows < NP，并安全索引。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/qfnmx_moe_prefill.py"
s = open(p).read()

# 1) _moe_gemm_sorted 增加 NP
s = s.replace(
    "    K: tl.constexpr, N: tl.constexpr, TOPK: tl.constexpr,\n"
    "    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,\n"
    "    W_E, W_N, S_E, S_N,\n"
    "):",
    "    K: tl.constexpr, N: tl.constexpr, TOPK: tl.constexpr,\n"
    "    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NP: tl.constexpr,\n"
    "    W_E, W_N, S_E, S_N,\n"
    "):",
)
s = s.replace(
    "    rows = tl.load(SORTED + pos)\n"
    "    valid = rows >= 0\n"
    "    tok = rows // TOPK\n"
    "    cols = pid_n * BN + tl.arange(0, BN)\n"
    "    acc = tl.zeros((BM, BN), tl.float32)",
    "    rows = tl.load(SORTED + pos)\n"
    "    valid = rows < NP\n"
    "    rows_s = tl.where(valid, rows, 0)\n"
    "    tok = rows_s // TOPK\n"
    "    cols = pid_n * BN + tl.arange(0, BN)\n"
    "    acc = tl.zeros((BM, BN), tl.float32)",
)

# 2) _down_store 增加 NP
s = s.replace(
    "def _down_store(ACC, Y, SORTED, H: tl.constexpr, TOPK: tl.constexpr,\n"
    "                BM: tl.constexpr, BN: tl.constexpr):",
    "def _down_store(ACC, Y, SORTED, H: tl.constexpr, TOPK: tl.constexpr,\n"
    "                BM: tl.constexpr, BN: tl.constexpr, NP: tl.constexpr):",
)
s = s.replace(
    "    rows = tl.load(SORTED + pos)\n"
    "    valid = rows >= 0\n"
    "    cols = pid_n * BN + tl.arange(0, BN)",
    "    rows = tl.load(SORTED + pos)\n"
    "    valid = rows < NP\n"
    "    cols = pid_n * BN + tl.arange(0, BN)",
)

# 3) 调用点补 NP
s = s.replace(
    "        H, N2, TOPK, BM, BN, BK,\n",
    "        H, N2, TOPK, BM, BN, BK, P,\n",
)
s = s.replace(
    "        I, H, TOPK, BM, BN, BK,\n",
    "        I, H, TOPK, BM, BN, BK, P,\n",
)
s = s.replace(
    "    _down_store[(nblk, triton.cdiv(H, 64))](ydown, y, sorted_ids, H, TOPK, BM, 64)",
    "    _down_store[(nblk, triton.cdiv(H, 64))](ydown, y, sorted_ids, H, TOPK, BM, 64, P)",
)
ast.parse(s)
open(p, "w").write(s)
print("sentinel fixed")
