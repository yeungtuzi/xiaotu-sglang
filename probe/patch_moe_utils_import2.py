"""确保 moe/utils.py 导入 get_exec 与 get_lora。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/utils.py"
s = open(p).read()
need = ["get_exec", "get_lora"]
import re
m = re.search(r"^from sglang\.srt\.runtime_context import ([^\n]+)$", s, re.M)
if m:
    names = [x.strip() for x in m.group(1).split(",") if x.strip()]
    for n in need:
        if n not in names:
            names.append(n)
    s = s[: m.start()] + "from sglang.srt.runtime_context import " + ", ".join(names) + s[m.end():]
else:
    lines = s.splitlines()
    idx = max(i for i, l in enumerate(lines[:80]) if l.startswith(("from ", "import ")))
    lines.insert(idx + 1, "from sglang.srt.runtime_context import get_exec, get_lora")
    s = "\n".join(lines) + "\n"
open(p, "w").write(s)
import ast
ast.parse(s)
print("imports ok")
