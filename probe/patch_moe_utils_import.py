"""moe/utils.py 补 get_exec 导入（追加的 fork 函数需要）。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/utils.py"
s = open(p).read()
if "from sglang.srt.runtime_context import get_exec" in s:
    print("already")
    raise SystemExit(0)
lines = s.splitlines()
idx = max(i for i, l in enumerate(lines[:80]) if l.startswith("from ") or l.startswith("import "))
lines.insert(idx + 1, "from sglang.srt.runtime_context import get_exec")
open(p, "w").write("\n".join(lines) + "\n")
import ast
ast.parse(open(p).read())
print("get_exec imported at", idx + 1)
