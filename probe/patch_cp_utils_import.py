"""cp/utils.py 补 is_cp_enabled / uses_mla_backend 导入（追加的 fork 函数需要）。"""
import ast
import re

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/cp/utils.py"
s = open(p).read()
need = {"is_cp_enabled": "from sglang.srt.layers.cp.base import is_cp_enabled"}
added = []
for name, imp in need.items():
    if re.search(rf"^(?:async\s+)?def {name}\b|^class {name}\b", s, re.M):
        continue
    if re.search(rf"^from [\w\.]+ import [^\n]*\b{name}\b", s, re.M):
        continue
    if not re.search(rf"\b{name}\b", s):
        continue
    lines = s.splitlines()
    idx = 0
    for i, l in enumerate(lines[:60]):
        if l.startswith(("import ", "from ")):
            idx = i
    lines.insert(idx + 1, imp)
    s = "\n".join(lines) + "\n"
    added.append(imp)
open(p, "w").write(s)
ast.parse(s)
print("added:", added)
