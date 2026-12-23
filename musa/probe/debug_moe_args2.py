"""无条件一次性打印 MoE launcher 实参（诊断 mxfp4 走向）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py"
s = open(p).read()
if "QFNMX_DBG_ARGS2" in s:
    print("already")
    raise SystemExit(0)
old = """    # ===== END TO BE REFACTORED ====
    # QFNMX_DBG_ARGS: 排查 mxfp4 数值
    if _MXFP4_W4A16 and not globals().get("_qfnmx_dbg_done"):"""
new = """    # ===== END TO BE REFACTORED ====
    # QFNMX_DBG_ARGS: 排查 mxfp4 数值
    if not globals().get("_qfnmx_dbg_done"):"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
s = s.replace(
    '"[QFNMX_DBG_ARGS] "',
    '"[QFNMX_DBG_ARGS2] flag=%s " % _MXFP4_W4A16 + ',
    1,
)
open(p, "w").write(s)
ast.parse(s)
print("unconditional debug")
