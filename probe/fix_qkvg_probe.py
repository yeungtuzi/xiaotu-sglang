"""修复上一步注入的 %%/%% 转义错误：把 %% 还原成 %。"""
import ast

DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
src = open(DST).read()
if "%%" not in src:
    print("no %% found")
else:
    src = src.replace("%%", "%")
    open(DST, "w").write(src)
    print("fixed %% escapes")
try:
    ast.parse(open(DST).read())
    print("syntax ok")
except SyntaxError as e:
    print("still broken:", e.lineno, e.msg)
