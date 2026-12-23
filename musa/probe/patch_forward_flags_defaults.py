"""给 0.5.16 的 ForwardFlags._DEFAULTS 补齐 fork 使用的 flags（默认 False）。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/runtime_context.py"
s = open(p).read()
if "sp_active" in s:
    print("already")
    raise SystemExit(0)
old = '    _DEFAULTS = {\n        "multi_stream": False,'
new = ('    _DEFAULTS = {\n'
       '        # QFNMX: fork 侧使用、0.5.16 未声明的 flags（默认关闭）\n'
       '        "sp_active": False,\n'
       '        "sp_moe_keeps_local_rows": False,\n'
       '        "multi_stream": False,')
assert old in s, "anchor missing"
s = s.replace(old, new, 1)
open(p, "w").write(s)
import ast
ast.parse(s)
print("forward flags added")
