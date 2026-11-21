"""修正 mxfp4_lut 传参：改成位置参数（kernel 按位置接收），去掉关键字。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py"
s = open(p).read()
if "QFNMX call arity" in s:
    print("already")
    raise SystemExit(0)
# 去掉之前加的关键字
kw = "            mxfp4_lut_ptr=_mxfp4_lut(B.device) if _MXFP4_W4A16 else B_scale,\n"
assert kw in s
s = s.replace(kw, "", 1)
# 在 gptq_awq 调用处按位置插入（B_zp 之后）
old = """            B_scale,
            B_zp,
            topk_weights,"""
new = """            B_scale,
            B_zp,
            # QFNMX call arity: mxfp4 LUT（关闭时传 B_scale 占位）
            _mxfp4_lut(A.device) if _MXFP4_W4A16 else B_scale,
            topk_weights,"""
n = s.count(old)
assert n >= 1, "call anchor"
s = s.replace(old, new)
open(p, "w").write(s)
ast.parse(s)
print("call arity fixed at", n, "sites")
