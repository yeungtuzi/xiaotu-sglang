"""修复 fork 树探针的 %% 转义。"""
import ast

DST = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/models/qwen4_exp.py"
src = open(DST).read()
if "%%" in src:
    src = src.replace("%%", "%")
    open(DST, "w").write(src)
    print("fixed")
try:
    ast.parse(open(DST).read())
    print("syntax ok")
except SyntaxError as e:
    print("still broken", e.lineno, e.msg)
