"""_PLEBatch: msgspec.Struct -> NamedTuple（dynamo/torch.compile 需要）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_PLEBATCH_NT" in s:
    print("already")
    raise SystemExit(0)
old = "class _PLEBatch(msgspec.Struct, frozen=True):"
new = "class _PLEBatch(NamedTuple):  # QFNMX_PLEBATCH_NT: msgspec.Struct -> NamedTuple"
assert old in s, "anchor"
s = s.replace(old, new, 1)
if "from typing import" in s and "NamedTuple" not in s.split("class _PLEBatch")[0]:
    # 在 typing 导入里补 NamedTuple
    import re

    m = re.search(r"from typing import ([^\n]+)", s)
    if m and "NamedTuple" not in m.group(1):
        s = s.replace(m.group(0), f"from typing import {m.group(1)}, NamedTuple", 1)
open(P, "w").write(s)
ast.parse(s)
print("plebatch -> NamedTuple")
