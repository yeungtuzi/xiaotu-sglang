"""输出转储不再依赖输入转储的标志。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_Y_FREE" in s:
    print("already"); raise SystemExit(0)
old = '''                and globals().get("_qfnmx_moe_d2")
                and not globals().get("_qfnmx_moe_d2o")
            ):
                globals()["_qfnmx_moe_d2o"] = True'''
new = '''            ):  # QFNMX_Y_FREE'''
if s.count(old) == 1:
    s = s.replace(old, new, 1)
else:
    # 已经被 QFNMX_CAUSAL 改过：去掉 d2 依赖
    old2 = '''                and globals().get("_qfnmx_moe_d2")
            ):  # QFNMX_CAUSAL multi'''
    if s.count(old2) == 1:
        s = s.replace(old2, '''            ):  # QFNMX_Y_FREE''', 1)
    else:
        print("anchor missing")
        raise SystemExit(1)
ast.parse(s)
open(p, "w").write(s)
print("y-free installed")
