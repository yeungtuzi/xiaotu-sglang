"""让 0.5.16 的 qwen3_5 层 __init__ 接受 build_stages（fork 的 qwen4 子类会传）。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen3_5.py"
s = open(p).read()
if "build_stages" in s:
    print("already patched")
    raise SystemExit(0)
old = "        is_nextn: bool = False,\n    ) -> None:"
new = "        is_nextn: bool = False,\n        build_stages: bool = True,\n    ) -> None:"
n = s.count(old)
s = s.replace(old, new)
open(p, "w").write(s)
import ast
ast.parse(s)
print("build_stages kwarg added to", n, "constructors")
